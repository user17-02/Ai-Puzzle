################################################################################
# Hybrid AI Puzzle / Activity Book Backend (KDP 6×9)
# - Sudoku: deterministic generator
# - Wordsearch: deterministic grid
# - Maze: deterministic generator + solved path
# - Crossword: pure-Python 9×9 generator (mixed themes) + AI wordlists/clues
# - Replicate Llama-3.1-70B for themes/words/clues
# - Optional CrewAI orchestration (local, if installed)
################################################################################

import os
import io
import json
import random
from typing import List, Literal, Dict, Any, Tuple, Optional
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

from openai import OpenAI

# Optional: Replicate + CrewAI
import replicate

try:
    from crewai import Agent, Task, Crew, Process  # still used to detect install
    HAVE_CREWAI = True
except ImportError:
    HAVE_CREWAI = False

USE_CREWAI = os.getenv("USE_CREWAI", "0") == "1"

# =============================================================================
# ENV + CLIENTS
# =============================================================================

def get_featherless_client() -> OpenAI:
    api_key = os.getenv("FEATHERLESS_API_KEY")
    if not api_key:
        raise RuntimeError("FEATHERLESS_API_KEY missing.")
    return OpenAI(api_key=api_key, base_url="https://api.featherless.ai/v1")

FEATHERLESS_MODEL = os.getenv(
    "FEATHERLESS_MODEL",
    "meta-llama/Llama-3.1-8B-Instruct"
)

REPLICATE_MODEL = os.getenv(
    "REPLICATE_MODEL",
    "meta/meta-llama-3.1-70b-instruct"
)

def replicate_complete(prompt: str, system: Optional[str] = None) -> str:
    """Call Replicate Llama-3.1-70B and return full text."""
    token = os.getenv("REPLICATE_API_TOKEN")
    if not token:
        raise RuntimeError("REPLICATE_API_TOKEN missing.")
    os.environ["REPLICATE_API_TOKEN"] = token

    # For Llama instruct models Replicate typically uses 'prompt'
    full_prompt = prompt if system is None else f"<<SYS>>{system}\n<</SYS>>\n\n{prompt}"
    out = replicate.run(
        REPLICATE_MODEL,
        input={
            "prompt": full_prompt,
            "max_tokens": 1024,
            "temperature": 0.4,
            "top_p": 0.9
        }
    )
    # `out` is usually a generator of strings
    return "".join(list(out))

# =============================================================================
# TYPES
# =============================================================================

PuzzleType = Literal["sudoku", "wordsearch", "crossword", "maze"]
DifficultyType = Literal["easy", "medium", "hard"]

class PuzzleRequest(BaseModel):
    puzzle_type: PuzzleType
    difficulty: DifficultyType
    count: int = Field(1, ge=1, le=100)

class GeneratedPuzzle(BaseModel):
    index: int
    puzzle_type: PuzzleType
    difficulty: DifficultyType
    question: Dict[str, Any]
    answer: Dict[str, Any]

# Context produced by AI pipeline (theme/words/clues)
class AIPuzzleContext(BaseModel):
    theme: Optional[str] = None
    words: Optional[List[str]] = None
    clues: Optional[Dict[str, str]] = None

# =============================================================================
# GENERIC HELPERS
# =============================================================================

def extract_json(raw: str) -> Dict[str, Any]:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except Exception:
        pass
    s = raw.find("{")
    e = raw.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No JSON found in model output.")
    return json.loads(raw[s:e+1])

# =============================================================================
# AI PIPELINE (Replicate + optional CrewAI)
#   Run ONCE per /generate request (book-level theme & lists)
# =============================================================================

def ai_choose_theme(puzzle_type: PuzzleType, level: DifficultyType, count: int) -> Optional[str]:
    """Use Replicate to choose a short theme string."""
    try:
        prompt = f"""
You are designing a commercial puzzle book.
Choose ONE short, clear theme for a {puzzle_type.upper()} puzzle set, difficulty = {level}, count = {count}.

Examples of good themes:
- "Ocean Animals"
- "Space Travel"
- "Fruits and Vegetables"
- "World Landmarks"
- "Jobs and Professions"

Return STRICT JSON:

{{
  "theme": "One short theme name here"
}}
"""
        txt = replicate_complete(prompt)
        data = extract_json(txt)
        theme = data.get("theme", "")
        theme = " ".join(theme.split())
        return theme or None
    except Exception:
        return None

def ai_generate_wordlist(theme: Optional[str], puzzle_type: PuzzleType,
                         level: DifficultyType, min_words: int, max_words: int) -> Optional[List[str]]:
    """Use Replicate to generate a clean word list."""
    try:
        theme_str = theme or "mixed general topics"
        prompt = f"""
You generate clean wordlists for puzzles.

Goal:
- Generate {min_words} to {max_words} UNIQUE words for a {puzzle_type.upper()} puzzle.
- Theme: {theme_str}
- Difficulty: {level}

Rules:
- All words MUST be uppercase A–Z only.
- No spaces, no hyphens, no punctuation.
- Each word length between 3 and 12 characters.
- Remove duplicates.
- Avoid offensive or adult content.

Return STRICT JSON:

{{
  "words": ["WORD1","WORD2","WORD3", "..."]
}}
"""
        txt = replicate_complete(prompt)
        data = extract_json(txt)
        words = data.get("words", [])
        clean: List[str] = []
        for w in words:
            w = "".join(ch for ch in str(w).upper() if ch.isalpha())
            if 3 <= len(w) <= 12 and w not in clean:
                clean.append(w)
        if len(clean) < min_words:
            return None
        return clean[:max_words]
    except Exception:
        return None

def ai_generate_clues(words: List[str], theme: Optional[str]) -> Optional[Dict[str, str]]:
    """Generate clues for crossword words via Replicate."""
    try:
        if not words:
            return None
        theme_str = theme or "General"
        prompt = f"""
You generate SHORT, friendly crossword clues.

Theme: {theme_str}

Words:
{json.dumps(words)}

For EACH word, create 1 short clue (max 10 words, no word length hints).

Return STRICT JSON:

{{
  "clues": [
    {{"word": "APPLE", "clue": "Red or green fruit"}},
    ...
  ]
}}
"""
        txt = replicate_complete(prompt)
        data = extract_json(txt)
        clue_items = data.get("clues", [])
        mapping: Dict[str, str] = {}
        for item in clue_items:
            w = "".join(ch for ch in str(item.get("word", "")).upper() if ch.isalpha())
            clue = str(item.get("clue", "")).strip()
            if w and clue and w in words:
                mapping[w] = clue
        if not mapping:
            return None
        return mapping
    except Exception:
        return None

def run_ai_pipeline_simple(puzzle_type: PuzzleType, level: DifficultyType,
                           count: int) -> AIPuzzleContext:
    """
    Simple, non-CrewAI pipeline:
    - Choose theme
    - Generate wordlists for wordsearch/crossword
    - Generate clues for crossword
    """
    theme = ai_choose_theme(puzzle_type, level, count)

    words: Optional[List[str]] = None
    clues: Optional[Dict[str, str]] = None

    if puzzle_type in ("wordsearch", "crossword"):
        min_words = 10
        max_words = 20
        words = ai_generate_wordlist(theme, puzzle_type, level, min_words, max_words)

    if puzzle_type == "crossword" and words:
        clues = ai_generate_clues(words, theme)

    return AIPuzzleContext(theme=theme, words=words, clues=clues)


def run_ai_pipeline_with_crewai(puzzle_type: PuzzleType, level: DifficultyType,
                                count: int) -> AIPuzzleContext:
    """
    CrewAI orchestrated pipeline using external crew folder.

    - Tries to import and run `build_crewai_pipeline` from puzzle/src/puzzle/crew.py
    - If anything fails, falls back gracefully to the simple pipeline.
    """
    # If CrewAI library itself is missing, just use simple pipeline
    if not HAVE_CREWAI:
        return run_ai_pipeline_simple(puzzle_type, level, count)

    # Lazy import here to avoid circular import issues:
    try:
        from puzzle.src.puzzle.crew import build_crewai_pipeline
    except Exception:
        # crew folder not available or import failed
        return run_ai_pipeline_simple(puzzle_type, level, count)

    try:
        crew = build_crewai_pipeline(puzzle_type, level, count)
        # Kick off the crew. The real work is done inside your tools.
        crew.kickoff({
            "ptype": puzzle_type,
            "difficulty": level,
            "count": count,
        })
    except Exception:
        # Never let CrewAI errors break puzzle generation.
        pass

    # Always rely on our deterministic, validated simple pipeline
    return run_ai_pipeline_simple(puzzle_type, level, count)


def run_ai_pipeline(puzzle_type: PuzzleType, level: DifficultyType,
                    count: int) -> AIPuzzleContext:
    """
    Public AI pipeline entry:
    - If USE_CREWAI=1 and crewai installed => try CrewAI orchestration
    - Else use simple pipeline
    If anything fails => returns empty context.
    """
    try:
        if USE_CREWAI and HAVE_CREWAI:
            ctx = run_ai_pipeline_with_crewai(puzzle_type, level, count)
        else:
            ctx = run_ai_pipeline_simple(puzzle_type, level, count)
        return ctx
    except Exception:
        return AIPuzzleContext()

# =============================================================================
# SUDOKU (unchanged deterministic generator)
# =============================================================================

def _is_safe(board, row, col, num):
    if any(board[row][c] == num for c in range(9)):
        return False
    if any(board[r][col] == num for r in range(9)):
        return False
    br = row - row % 3
    bc = col - col % 3
    for r in range(br, br+3):
        for c in range(bc, bc+3):
            if board[r][c] == num:
                return False
    return True

def _fill_sudoku(board) -> bool:
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                nums = list(range(1, 10))
                random.shuffle(nums)
                for num in nums:
                    if _is_safe(board, r, c, num):
                        board[r][c] = num
                        if _fill_sudoku(board):
                            return True
                        board[r][c] = 0
                return False
    return True

def generate_full_sudoku() -> List[List[int]]:
    board = [[0]*9 for _ in range(9)]
    _fill_sudoku(board)
    return board

def remove_sudoku_cells(board: List[List[int]], difficulty: DifficultyType) -> List[List[int]]:
    clues = {"easy": 40, "medium": 32, "hard": 26}[difficulty]
    total = 81
    remove_count = total - clues
    puzzle = [row[:] for row in board]
    cells = [(r, c) for r in range(9) for c in range(9)]
    random.shuffle(cells)
    removed = 0
    for r, c in cells:
        if removed >= remove_count:
            break
        if puzzle[r][c] != 0:
            puzzle[r][c] = 0
            removed += 1
    return puzzle

def generate_sudoku_puzzle(level: DifficultyType) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    solution = generate_full_sudoku()
    puzzle = remove_sudoku_cells(solution, level)
    return {"grid": puzzle}, {"grid": solution}

# =============================================================================
# WORDSEARCH (deterministic grid, AI-driven wordlist if available)
# =============================================================================

DEFAULT_WORDSEARCH_WORDS = [
    "HORSE", "CLOUD", "RABBIT", "EAGLE", "FALCON",
    "LEOPARD", "TIGER", "BEAR", "DEER", "MOOSE",
    "RHINO", "LIONESS", "CAMPER", "CANOPY", "RAINFOREST", "BUTTERFLY"
]

def get_wordsearch_words(level: DifficultyType, ai_words: Optional[List[str]] = None) -> List[str]:
    if ai_words and len(ai_words) >= 8:
        words = ai_words[:]
        random.shuffle(words)
        return words
    # fallback Featherless
    try:
        client = get_featherless_client()
        prompt = """
Return JSON ONLY:

{
  "words": ["HORSE","CLOUD","RABBIT","EAGLE","TIGER","... 10–16 words total ..."]
}

Rules:
- 'words' must be 10 to 16 UNIQUE strings.
- All words UPPERCASE A–Z only.
- Length of each word between 3 and 12.
- Theme: animals, nature, outdoors.
"""
        resp = client.chat.completions.create(
            model=FEATHERLESS_MODEL,
            messages=[
                {"role": "system", "content": "You output strict JSON with word lists only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.6,
            max_tokens=512,
        )
        data = extract_json(resp.choices[0].message.content)
        words = data.get("words", [])
        clean = []
        for w in words:
            w = "".join(ch for ch in w.upper() if ch.isalpha())
            if 3 <= len(w) <= 12 and w not in clean:
                clean.append(w)
        if len(clean) >= 10:
            return clean[:16]
    except Exception:
        pass
    words = DEFAULT_WORDSEARCH_WORDS[:]
    random.shuffle(words)
    return words[:12]

DIRECTIONS = [
    (0, 1, "RIGHT"),
    (0, -1, "LEFT"),
    (1, 0, "DOWN"),
    (-1, 0, "UP"),
    (1, 1, "DOWNRIGHT"),
    (1, -1, "DOWNLEFT"),
    (-1, 1, "UPRIGHT"),
    (-1, -1, "UPLEFT"),
]
DIR_MAP = {name: (dr, dc) for (dr, dc, name) in DIRECTIONS}

def generate_wordsearch_grid(words: List[str], level: DifficultyType):
    if level == "easy":
        rows, cols = 10, 16
    elif level == "medium":
        rows, cols = 12, 18
    else:
        rows, cols = 14, 20

    grid = [[""]*cols for _ in range(rows)]
    positions = []

    for w in sorted(words, key=len, reverse=True):
        placed = False
        attempts = 200
        wlen = len(w)
        while not placed and attempts > 0:
            attempts -= 1
            dr, dc, dname = random.choice(DIRECTIONS)
            r = random.randint(0, rows-1)
            c = random.randint(0, cols-1)
            end_r = r + dr*(wlen-1)
            end_c = c + dc*(wlen-1)
            if not (0 <= end_r < rows and 0 <= end_c < cols):
                continue
            ok = True
            rr, cc = r, c
            for ch in w:
                if grid[rr][cc] not in ("", ch):
                    ok = False
                    break
                rr += dr
                cc += dc
            if not ok:
                continue
            rr, cc = r, c
            for ch in w:
                grid[rr][cc] = ch
                rr += dr
                cc += dc
            positions.append({"word": w, "row": r, "col": c, "dir": dname})
            placed = True

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "":
                grid[r][c] = chr(ord("A") + random.randint(0, 25))

    grid_str = ["".join(row) for row in grid]
    return grid_str, positions

def generate_wordsearch_puzzle(level: DifficultyType, ai_ctx: Optional[AIPuzzleContext] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ai_words = (ai_ctx.words if ai_ctx else None)
    words = get_wordsearch_words(level, ai_words=ai_words)
    grid, positions = generate_wordsearch_grid(words, level)
    question = {"grid": grid, "words": words}
    answer = {"grid": grid, "word_positions": positions}
    return question, answer

# =============================================================================
# MAZE (deterministic, theme not used in grid)
# =============================================================================

def generate_maze_cells(width: int, height: int):
    w, h = width, height
    visited = [[False]*w for _ in range(h)]
    cw, ch = 2*w+1, 2*h+1
    maze = [["#"]*cw for _ in range(ch)]

    def carve(r, c):
        visited[r][c] = True
        maze[2*r+1][2*c+1] = "."
        dirs = [(0,1),(1,0),(-1,0),(0,-1)]
        random.shuffle(dirs)
        for dr, dc in dirs:
            nr, nc = r+dr, c+dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc]:
                maze[2*r+1+dr][2*c+1+dc] = "."
                carve(nr, nc)

    carve(0, 0)
    maze[1][1] = "S"
    maze[ch-2][cw-2] = "E"
    return ["".join(row) for row in maze]

def solve_maze_path(grid: List[str]) -> List[Tuple[int, int]]:
    rows = len(grid)
    cols = len(grid[0])
    start = end = None
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "S":
                start = (r, c)
            elif grid[r][c] == "E":
                end = (r, c)
    if not start or not end:
        return []

    from collections import deque
    q = deque([start])
    parents = {start: None}
    while q:
        r, c = q.popleft()
        if (r, c) == end:
            break
        for dr, dc in [(0,1),(0,-1),(1,0),(-1,0)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols:
                ch = grid[nr][nc]
                if ch in (".","S","E") and (nr, nc) not in parents:
                    parents[(nr,nc)] = (r,c)
                    q.append((nr,nc))

    if end not in parents:
        return []
    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = parents[cur]
    path.reverse()
    return path

def generate_maze_puzzle(level: DifficultyType, ai_ctx: Optional[AIPuzzleContext] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if level == "easy":
        w, h = 8, 8
    elif level == "medium":
        w, h = 12, 12
    else:
        w, h = 16, 16
    maze = generate_maze_cells(w, h)
    path = solve_maze_path(maze)
    question = {"grid": maze}
    if ai_ctx and ai_ctx.theme:
        question["theme"] = ai_ctx.theme
    answer = {
        "grid": maze,
        "path": [{"row": r, "col": c} for (r, c) in path],
    }
    return question, answer

# =============================================================================
# CROSSWORD (pure Python 9×9, AI wordlists & clues if available)
# =============================================================================

CROSSWORD_THEMES: Dict[str, List[Tuple[str, str]]] = {
    "ANIMALS": [
        ("CAT", "Small feline pet"),
        ("DOG", "Common barking pet"),
        ("LION", "Big cat, king of jungle"),
        ("TIGER", "Striped big cat"),
        ("BEAR", "Large forest animal"),
        ("EAGLE", "Bird of prey"),
        ("MOUSE", "Small squeaking rodent"),
        ("WHALE", "Huge ocean mammal"),
        ("SNAKE", "Legless reptile"),
        ("ZEBRA", "Striped African animal"),
        ("CAMEL", "Desert animal with humps"),
        ("PANDA", "Black and white bear"),
        ("RABBIT", "Long-eared hopper"),
        ("HORSE", "Animal used for riding"),
        ("FROG", "Green jumping amphibian"),
    ],
    "FOOD": [
        ("BREAD", "Loaf from the bakery"),
        ("APPLE", "Red or green fruit"),
        ("PIZZA", "Cheesy Italian dish"),
        ("PASTA", "Italian noodles"),
        ("RICE", "Grain eaten with curry"),
        ("CHEESE", "Milk turned into a block"),
        ("SALAD", "Mixed raw vegetables"),
        ("SUGAR", "Sweet white crystals"),
        ("HONEY", "Bee-made sweet syrup"),
        ("CAKE", "Sweet baked dessert"),
        ("GRAPE", "Small round fruit"),
        ("ONION", "Vegetable that makes you cry"),
        ("GARLIC", "Pungent cooking bulb"),
        ("BURGER", "Patty in a bun"),
    ],
    "JOBS": [
        ("TEACHER", "Person who works in a classroom"),
        ("DOCTOR", "Medical professional"),
        ("NURSE", "Helps patients in hospital"),
        ("ARTIST", "Creates drawings or paintings"),
        ("ENGINEER", "Designs machines or bridges"),
        ("CHEF", "Professional cook"),
        ("DRIVER", "Operates a vehicle"),
        ("FARMER", "Grows crops and animals"),
        ("LAWYER", "Represents clients in court"),
        ("WRITER", "Creates stories or books"),
    ],
    "TRAVEL": [
        ("TRAIN", "Long vehicle on tracks"),
        ("PLANE", "Flies in the sky"),
        ("HOTEL", "Place to sleep when travelling"),
        ("TICKET", "You need this to board"),
        ("MAP", "Shows roads and cities"),
        ("SUITCASE", "Bag for clothes on trips"),
        ("BEACH", "Sandy place by the sea"),
        ("AIRPORT", "Big place for airplanes"),
        ("METRO", "Underground city train"),
        ("TAXI", "Car you can hire"),
    ],
    "SCHOOL": [
        ("PEN", "Tool used for writing"),
        ("PENCIL", "Wooden writing stick"),
        ("DESK", "Student table"),
        ("BOARD", "Teacher writes on this"),
        ("BOOK", "You read this"),
        ("HOMEWORK", "Tasks to do at home"),
        ("TEST", "Short exam"),
        ("UNIFORM", "Clothes for school"),
        ("TEACHER", "Person who explains lessons"),
    ],
    "NATURE": [
        ("RIVER", "Long flowing water"),
        ("FOREST", "Area full of trees"),
        ("MOUNTAIN", "Tall natural peak"),
        ("LAKE", "Water surrounded by land"),
        ("CLOUD", "White shape in sky"),
        ("STORM", "Strong wind and rain"),
        ("RAIN", "Water falling from sky"),
        ("SUN", "Star that warms Earth"),
        ("FLOWER", "Colorful plant blossom"),
        ("GRASS", "Green ground cover"),
    ],
    "SPORTS": [
        ("SOCCER", "Game with ball and goal"),
        ("TENNIS", "Game with rackets and net"),
        ("CRICKET", "Bat-and-ball game"),
        ("BOXING", "Sport with gloves and ring"),
        ("SWIM", "Move through water"),
        ("RUGBY", "Oval-ball field sport"),
        ("GOLF", "Hit ball into holes"),
        ("SKATE", "Glide on ice or wheels"),
        ("YOGA", "Stretching exercise from India"),
        ("DANCE", "Move your body to music"),
    ],
}

STATIC_CROSSWORD_ANSWER = [
    "CAT#DOG",
    "A##EEL",
    "RAT#OWL",
    "###PIG",
    "HEN#COW",
    "EEL###",
    "BAT#ANT",
]

def make_question_from_answer(answer_grid: List[str]) -> List[str]:
    return [
        "".join("#" if ch == "#" else "." for ch in row)
        for row in answer_grid
    ]

STATIC_CROSSWORD_QUESTION = make_question_from_answer(STATIC_CROSSWORD_ANSWER)

STATIC_CROSSWORD_ACROSS = [
    "Small feline",
    "Pet that barks",
    "Sea creature",
    "Rodent",
    "Farm bird",
    "Farm animal",
    "Another sea creature",
    "Flying mammal",
    "Tiny insect",
]

STATIC_CROSSWORD_DOWN = [
    "Vehicle type (3)",
    "House pet",
    "Nocturnal bird",
    "Young farm animal",
    "Barn animal",
    "More fish",
    "Another animal",
    "Insect again",
]

def generate_static_crossword() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    q = {
        "grid": STATIC_CROSSWORD_QUESTION,
        "across_clues": STATIC_CROSSWORD_ACROSS,
        "down_clues": STATIC_CROSSWORD_DOWN,
    }
    a = {"grid": STATIC_CROSSWORD_ANSWER}
    return q, a

def build_crossword_grid(words: List[str], size: int = 9) -> Optional[List[List[str]]]:
    grid = [[" "]*size for _ in range(size)]
    if not words:
        return None

    first = words[0]
    if len(first) > size:
        return None
    row0 = size // 2
    col0 = (size - len(first)) // 2
    for j, ch in enumerate(first):
        grid[row0][col0 + j] = ch

    placed_any = [first]

    for word in words[1:]:
        placed = False
        positions = [(r, c) for r in range(size) for c in range(size)
                     if grid[r][c] != " "]
        random.shuffle(positions)
        for (r, c) in positions:
            existing_ch = grid[r][c]
            for idx, ch in enumerate(word):
                if ch != existing_ch:
                    continue

                # horizontal
                start_c = c - idx
                start_r = r
                if 0 <= start_c and start_c + len(word) <= size:
                    ok = True
                    for j, ch2 in enumerate(word):
                        rr, cc = start_r, start_c + j
                        cell = grid[rr][cc]
                        if cell != " " and cell != ch2:
                            ok = False
                            break
                    if ok:
                        for j, ch2 in enumerate(word):
                            grid[start_r][start_c + j] = ch2
                        placed = True
                        break

                if placed:
                    break

                # vertical
                start_r = r - idx
                start_c = c
                if 0 <= start_r and start_r + len(word) <= size:
                    ok = True
                    for j, ch2 in enumerate(word):
                        rr, cc = start_r + j, start_c
                        cell = grid[rr][cc]
                        if cell != " " and cell != ch2:
                            ok = False
                            break
                    if ok:
                        for j, ch2 in enumerate(word):
                            grid[start_r + j][start_c] = ch2
                        placed = True
                        break

            if placed:
                break

        if placed:
            placed_any.append(word)

    if len(placed_any) < 4:
        return None

    for r in range(size):
        for c in range(size):
            if grid[r][c] == " ":
                grid[r][c] = "#"

    return grid

def build_clue_lists(grid: List[str], clue_map: Dict[str, str]) -> Tuple[List[str], List[str]]:
    rows = len(grid)
    cols = len(grid[0])
    across_clues: List[str] = []
    down_clues: List[str] = []

    # Across
    for r in range(rows):
        c = 0
        while c < cols:
            if grid[r][c] == "#":
                c += 1
                continue
            start_c = c
            while c < cols and grid[r][c] != "#":
                c += 1
            word = grid[r][start_c:c]
            word_str = "".join(word)
            if len(word_str) >= 2:
                clue = clue_map.get(word_str, f"Word: {word_str.lower()}")
                across_clues.append(clue)

    # Down
    for c in range(cols):
        r = 0
        while r < rows:
            if grid[r][c] == "#":
                r += 1
                continue
            start_r = r
            while r < rows and grid[r][c] != "#":
                r += 1
            word = [grid[rr][c] for rr in range(start_r, r)]
            word_str = "".join(word)
            if len(word_str) >= 2:
                clue = clue_map.get(word_str, f"Word: {word_str.lower()}")
                down_clues.append(clue)

    return across_clues, down_clues

def generate_crossword_puzzle(level: DifficultyType, ai_ctx: Optional[AIPuzzleContext] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    size = 9
    target_words = {"easy": 6, "medium": 8, "hard": 10}[level]

    # Use AI words + clues if available
    ai_words = ai_ctx.words if ai_ctx and ai_ctx.words else None
    ai_clues = ai_ctx.clues if ai_ctx and ai_ctx.clues else None

    candidates: List[str] = []
    clue_map: Dict[str, str] = {}

    if ai_words and len(ai_words) >= 6:
        w_clean: List[str] = []
        for w in ai_words:
            w2 = "".join(ch for ch in w.upper() if ch.isalpha())
            if 3 <= len(w2) <= size and w2 not in w_clean:
                w_clean.append(w2)
        random.shuffle(w_clean)
        candidates = w_clean[:max(target_words, 6)]
        if ai_clues:
            for w in candidates:
                if w in ai_clues:
                    clue_map[w] = ai_clues[w]

    # Fallback to static theme lists if AI missing / too short
    if not candidates or len(candidates) < 4:
        theme_names = list(CROSSWORD_THEMES.keys())
        for _ in range(5):
            theme_name = random.choice(theme_names)
            entries = CROSSWORD_THEMES[theme_name]
            words_all = [w for (w, clue) in entries if 3 <= len(w) <= size]
            if len(words_all) < 4:
                continue
            random.shuffle(words_all)
            candidates = words_all[:target_words]
            clue_map = {w: clue for (w, clue) in entries if w in candidates}
            break

    for _ in range(10):
        words = candidates[:]
        random.shuffle(words)
        grid_list = build_crossword_grid(words, size=size)
        if grid_list is None:
            continue
        grid_str = ["".join(row) for row in grid_list]
        across_clues, down_clues = build_clue_lists(grid_str, clue_map)
        if not across_clues and not down_clues:
            continue
        q = {
            "grid": make_question_from_answer(grid_str),
            "across_clues": across_clues,
            "down_clues": down_clues,
        }
        if ai_ctx and ai_ctx.theme:
            q["theme"] = ai_ctx.theme
        a = {"grid": grid_str}
        return q, a

    return generate_static_crossword()

# =============================================================================
# PUZZLE DISPATCH
# =============================================================================

def generate_single_puzzle(ptype: PuzzleType, level: DifficultyType, index: int,
                           ai_ctx: Optional[AIPuzzleContext]) -> GeneratedPuzzle:
    if ptype == "sudoku":
        q, a = generate_sudoku_puzzle(level)
    elif ptype == "wordsearch":
        q, a = generate_wordsearch_puzzle(level, ai_ctx=ai_ctx)
    elif ptype == "maze":
        q, a = generate_maze_puzzle(level, ai_ctx=ai_ctx)
    elif ptype == "crossword":
        q, a = generate_crossword_puzzle(level, ai_ctx=ai_ctx)
    else:
        raise ValueError("Unknown puzzle type")

    return GeneratedPuzzle(
        index=index,
        puzzle_type=ptype,
        difficulty=level,
        question=q,
        answer=a
    )

def generate_puzzles(req: PuzzleRequest) -> List[GeneratedPuzzle]:
    # Run AI pipeline ONCE per request (per "book")
    ai_ctx = run_ai_pipeline(req.puzzle_type, req.difficulty, req.count)
    puzzles: List[GeneratedPuzzle] = []
    for i in range(1, req.count+1):
        puzzles.append(generate_single_puzzle(req.puzzle_type, req.difficulty, i, ai_ctx))
    return puzzles

# =============================================================================
# PDF CONSTANTS
# =============================================================================

PAGE_WIDTH = 6 * inch
PAGE_HEIGHT = 9 * inch
MARGIN = 0.5 * inch

# =============================================================================
# PDF HELPERS
# =============================================================================

def draw_wrapped(c, text, x, y, w, size=9):
    from reportlab.pdfbase.pdfmetrics import stringWidth
    c.setFont("Helvetica", size)
    words = text.split()
    line = ""
    yy = y
    for w2 in words:
        test = (line + " " + w2).strip()
        if stringWidth(test, "Helvetica", size) <= w:
            line = test
        else:
            c.drawString(x, yy, line)
            yy -= size + 2
            line = w2
    if line:
        c.drawString(x, yy, line)

# =============================================================================
# RENDERERS (same as before)
# =============================================================================

def render_sudoku(c: canvas.Canvas, grid: List[List[int]]):
    n = 9
    size = min(PAGE_WIDTH - 2*MARGIN, PAGE_HEIGHT - 3*MARGIN)
    cell = size / n
    sx = (PAGE_WIDTH - size) / 2
    sy = PAGE_HEIGHT - MARGIN

    for i in range(n+1):
        lw = 2 if i % 3 == 0 else 1
        c.setLineWidth(lw)
        c.line(sx, sy - i*cell, sx + size, sy - i*cell)
        c.line(sx + i*cell, sy, sx + i*cell, sy - size)

    c.setFont("Helvetica", 12)
    for r in range(9):
        for col in range(9):
            v = grid[r][col]
            if v != 0:
                x = sx + col*cell + cell/2
                y = sy - r*cell - cell*0.7
                c.drawCentredString(x, y, str(v))

def render_wordsearch_question(c: canvas.Canvas, p: GeneratedPuzzle):
    grid = p.question["grid"]
    words = p.question["words"]
    rows = len(grid)
    cols = len(grid[0])

    wmax = (PAGE_WIDTH - 2*MARGIN) * 0.7
    hmax = PAGE_HEIGHT - 3*MARGIN
    cell = min(wmax / cols, hmax / rows)
    W = cols * cell
    H = rows * cell
    sx = MARGIN
    sy = PAGE_HEIGHT - MARGIN

    c.setLineWidth(1)
    for r in range(rows+1):
        c.line(sx, sy - r*cell, sx + W, sy - r*cell)
    for col in range(cols+1):
        c.line(sx + col*cell, sy, sx + col*cell, sy - H)

    c.setFont("Helvetica", int(min(14, cell*0.8)))
    for r in range(rows):
        for col in range(cols):
            ch = grid[r][col]
            x = sx + col*cell + cell/2
            y = sy - r*cell - cell*0.7
            c.setFillColorRGB(0, 0, 0)
            c.drawCentredString(x, y, ch)

    wx = sx + W + 0.3*inch
    wy = sy
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(wx, wy, "Words:")
    wy -= 14
    c.setFont("Helvetica", 9)
    for w in words:
        c.drawString(wx, wy, w)
        wy -= 12

def render_wordsearch_answer(c: canvas.Canvas, p: GeneratedPuzzle):
    grid = p.answer["grid"]
    rows = len(grid)
    cols = len(grid[0])

    wmax = (PAGE_WIDTH - 2*MARGIN) * 0.7
    hmax = PAGE_HEIGHT - 3*MARGIN
    cell = min(wmax / cols, hmax / rows)
    W = cols * cell
    H = rows * cell
    sx = MARGIN
    sy = PAGE_HEIGHT - MARGIN

    highlight = set()
    for pos in p.answer.get("word_positions", []):
        w = pos["word"]
        r = pos["row"]
        c0 = pos["col"]
        dr, dc = DIR_MAP.get(pos["dir"], (0, 0))
        rr, cc = r, c0
        for _ in w:
            if 0 <= rr < rows and 0 <= cc < cols:
                highlight.add((rr, cc))
            rr += dr
            cc += dc

    c.setLineWidth(1)
    for r in range(rows+1):
        c.line(sx, sy - r*cell, sx + W, sy - r*cell)
    for col in range(cols+1):
        c.line(sx + col*cell, sy, sx + col*cell, sy - H)

    c.setFont("Helvetica", int(min(14, cell*0.8)))
    for r in range(rows):
        for col in range(cols):
            ch = grid[r][col]
            x = sx + col*cell + cell/2
            y = sy - r*cell - cell*0.7
            if (r, col) in highlight:
                c.setFillColorRGB(1, 0, 0)
            else:
                c.setFillColorRGB(0, 0, 0)
            c.drawCentredString(x, y, ch)

def compute_crossword_numbering(grid: List[str]):
    rows = len(grid)
    cols = len(grid[0])
    numbers = [[None]*cols for _ in range(rows)]
    across_starts = []
    down_starts = []
    num = 1
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "#":
                continue
            start_across = (c == 0 or grid[r][c-1] == "#") and (c+1 < cols and grid[r][c+1] != "#")
            start_down = (r == 0 or grid[r-1][c] == "#") and (r+1 < rows and grid[r+1][c] != "#")
            if start_across or start_down:
                numbers[r][c] = num
                if start_across:
                    across_starts.append((num, r, c))
                if start_down:
                    down_starts.append((num, r, c))
                num += 1
    return numbers, across_starts, down_starts

def render_crossword_question(c: canvas.Canvas, p: GeneratedPuzzle):
    q = p.question
    ans_grid = p.answer["grid"]
    q_grid = q["grid"]
    rows = len(q_grid)
    cols = len(q_grid[0])

    numbers, across_starts, down_starts = compute_crossword_numbering(ans_grid)

    maxW = PAGE_WIDTH - 2*MARGIN
    maxH = (PAGE_HEIGHT - 3*MARGIN) * 0.55
    cell = min(maxW / cols, maxH / rows)
    W = cols*cell
    H = rows*cell
    sx = (PAGE_WIDTH - W)/2
    sy = PAGE_HEIGHT - MARGIN

    for r in range(rows):
        for col in range(cols):
            x0 = sx + col*cell
            y0 = sy - r*cell - cell
            ch = q_grid[r][col]
            if ch == "#":
                c.setFillColorRGB(0,0,0)
                c.rect(x0, y0, cell, cell, fill=1, stroke=0)
                c.setFillColorRGB(0,0,0)
            else:
                c.rect(x0, y0, cell, cell, fill=0, stroke=1)
                num = numbers[r][col]
                if num is not None:
                    c.setFont("Helvetica", int(cell*0.35))
                    c.drawString(x0+cell*0.06, y0+cell*0.65, str(num))

    across_texts = q.get("across_clues", [])
    down_texts = q.get("down_clues", [])
    A = []
    for i, (num, r, c0) in enumerate(across_starts):
        txt = across_texts[i] if i < len(across_texts) else "Across clue"
        A.append(f"{num}. {txt}")
    D = []
    for i, (num, r, c0) in enumerate(down_starts):
        txt = down_texts[i] if i < len(down_texts) else "Down clue"
        D.append(f"{num}. {txt}")

    base_y = sy - H - 0.3*inch
    colW = (PAGE_WIDTH - 2*MARGIN) / 2
    x1 = MARGIN
    x2 = MARGIN + colW
    c.setFont("Helvetica-Bold", 10)
    c.drawString(x1, base_y, "Across")
    c.drawString(x2, base_y, "Down")
    yA = base_y - 16
    yD = base_y - 16
    c.setFont("Helvetica", 9)
    for line in A:
        draw_wrapped(c, line, x1, yA, colW-6)
        yA -= 22
    for line in D:
        draw_wrapped(c, line, x2, yD, colW-6)
        yD -= 22

def render_crossword_answer(c: canvas.Canvas, p: GeneratedPuzzle):
    grid = p.answer["grid"]
    rows = len(grid)
    cols = len(grid[0])
    maxW = PAGE_WIDTH - 2*MARGIN
    maxH = PAGE_HEIGHT - 3*MARGIN
    cell = min(maxW / cols, maxH / rows)
    W = cols*cell
    H = rows*cell
    sx = (PAGE_WIDTH - W)/2
    sy = PAGE_HEIGHT - MARGIN

    c.setFont("Helvetica", int(cell*0.5))
    for r in range(rows):
        for col in range(cols):
            x0 = sx + col*cell
            y0 = sy - r*cell - cell
            ch = grid[r][col]
            if ch == "#":
                c.setFillColorRGB(0,0,0)
                c.rect(x0, y0, cell, cell, fill=1, stroke=0)
                c.setFillColorRGB(0,0,0)
            else:
                c.rect(x0, y0, cell, cell, fill=0, stroke=1)
                c.drawCentredString(x0+cell/2, y0+cell*0.3, ch)

def render_maze(c: canvas.Canvas, grid: List[str], path: List[Tuple[int,int]] = None):
    rows = len(grid)
    cols = len(grid[0])
    maxW = PAGE_WIDTH - 2*MARGIN
    maxH = PAGE_HEIGHT - 3*MARGIN
    cell = min(maxW / cols, maxH / rows)
    W = cols*cell
    H = rows*cell
    sx = (PAGE_WIDTH - W)/2
    sy = PAGE_HEIGHT - MARGIN

    path_set = set(path or [])

    for r in range(rows):
        for col in range(cols):
            x0 = sx + col*cell
            y0 = sy - r*cell - cell
            ch = grid[r][col]
            if ch == "#":
                c.setFillColorRGB(0,0,0)
                c.rect(x0, y0, cell, cell, fill=1, stroke=0)
                c.setFillColorRGB(0,0,0)
            else:
                if (r, col) in path_set and ch not in ("S","E"):
                    c.setFillColorRGB(1, 0.8, 0.8)
                    c.rect(x0, y0, cell, cell, fill=1, stroke=1)
                    c.setFillColorRGB(0, 0, 0)
                else:
                    c.rect(x0, y0, cell, cell, fill=0, stroke=1)
                if ch in ("S","E"):
                    c.setFont("Helvetica-Bold", int(cell*0.55))
                    c.drawCentredString(x0+cell/2, y0+cell/3, ch)

# =============================================================================
# PDF EXPORT
# =============================================================================

def export_pdf(puzzles: List[GeneratedPuzzle]) -> io.BytesIO:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(PAGE_WIDTH, PAGE_HEIGHT))

    # Simple cover
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(PAGE_WIDTH/2, PAGE_HEIGHT-1.5*inch, "AI Puzzle Activity Book")
    c.setFont("Helvetica", 12)
    c.drawCentredString(PAGE_WIDTH/2, PAGE_HEIGHT-2.0*inch, "Generated by AI Puzzle/Activity Factory")
    c.setFont("Helvetica", 9)
    c.drawCentredString(PAGE_WIDTH/2, 1*inch, f"Generated {datetime.utcnow()} UTC")
    c.showPage()

    # Puzzles
    for p in puzzles:
        title = f"Puzzle {p.index}: {p.puzzle_type.upper()} ({p.difficulty})"
        c.setFont("Helvetica-Bold", 14)
        c.drawString(MARGIN, PAGE_HEIGHT-MARGIN, title)
        c.setFont("Helvetica", 10)
        c.drawString(MARGIN, PAGE_HEIGHT-MARGIN-16, "Question:")

        if p.puzzle_type == "sudoku":
            render_sudoku(c, p.question["grid"])
        elif p.puzzle_type == "wordsearch":
            render_wordsearch_question(c, p)
        elif p.puzzle_type == "crossword":
            render_crossword_question(c, p)
        elif p.puzzle_type == "maze":
            render_maze(c, p.question["grid"])

        c.showPage()

    # Answers
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(PAGE_WIDTH/2, PAGE_HEIGHT-2*inch, "Answers")
    c.showPage()

    for p in puzzles:
        title = f"Solution {p.index}: {p.puzzle_type.upper()}"
        c.setFont("Helvetica-Bold", 14)
        c.drawString(MARGIN, PAGE_HEIGHT-MARGIN, title)

        if p.puzzle_type == "sudoku":
            render_sudoku(c, p.answer["grid"])
        elif p.puzzle_type == "wordsearch":
            render_wordsearch_answer(c, p)
        elif p.pzzle_type == "crossword":
            render_crossword_answer(c, p)
        elif p.puzzle_type == "maze":
            path_coords = [(d["row"], d["col"]) for d in p.answer.get("path", [])]
            render_maze(c, p.answer["grid"], path_coords)

        c.showPage()

    c.save()
    buf.seek(0)
    return buf

# =============================================================================
# FASTAPI + CORS
# =============================================================================

app = FastAPI(title="Hybrid AI Puzzle / Activity Book Factory (KDP 6×9)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # or ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
def generate(req: PuzzleRequest):
    try:
        puzzles = generate_puzzles(req)
        pdf_stream = export_pdf(puzzles)
        filename = f"{req.puzzle_type}_{req.difficulty}_{req.count}_6x9.pdf"
        return StreamingResponse(
            pdf_stream,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename=\"{filename}\"'}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
