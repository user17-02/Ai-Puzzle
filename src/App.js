import React, { useState } from "react";
import {
  FaPuzzlePiece,
  FaDownload,
  FaGift,
  FaVolumeUp,
  FaVolumeMute,
  FaFilePdf,
} from "react-icons/fa";
import "./App.css";

function App() {
  const [puzzleType, setPuzzleType] = useState("crossword");
  const [difficulty, setDifficulty] = useState("easy");
  const [count, setCount] = useState(1);
  const [pdfUrl, setPdfUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [soundOn, setSoundOn] = useState(true);
  const [status, setStatus] = useState("");

  const toggleSound = () => setSoundOn(!soundOn);

  // ================================================
  // ✅ NEW generateBook() — matches backend main.py
  // ================================================
  const generateBook = async () => {
    try {
      setLoading(true);
      setStatus("🧩 Generating your puzzle...");

      const response = await fetch("http://127.0.0.1:8000/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          puzzle_type: puzzleType,
          difficulty: difficulty,
          count: Number(count),
        }),
      });

      if (!response.ok) {
        throw new Error("Failed to generate puzzle.");
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);

      setPdfUrl(url);
      setStatus("🎉 Puzzle ready! Download or preview below.");

    } catch (error) {
      console.error(error);
      setStatus("❌ Error generating puzzle.");
    } finally {
      setLoading(false);
    }
  };

  const downloadPDF = () => {
    if (!pdfUrl) return;
    const a = document.createElement("a");
    a.href = pdfUrl;
    a.download = `${puzzleType}_${difficulty}.pdf`;
    a.click();
  };

  return (
    <div className="App">
      <header className="header">
        <FaPuzzlePiece className="logo" />
        <h1>Puzzle Factory</h1>
        <p>Make fun printable puzzles — Crossword, Word Search, Sudoku & Maze!</p>

        <button className="sound-btn" onClick={toggleSound}>
          {soundOn ? (
            <>
              <FaVolumeUp /> Sound On
            </>
          ) : (
            <>
              <FaVolumeMute /> Sound Off
            </>
          )}
        </button>
      </header>

      <div className="generator">
        <div className="tabs">
          {["crossword", "wordsearch", "sudoku", "maze"].map((type) => (
            <button
              key={type}
              className={`tab ${puzzleType === type ? "active" : ""}`}
              onClick={() => setPuzzleType(type)}
            >
              {type.charAt(0).toUpperCase() + type.slice(1)}
            </button>
          ))}
        </div>

        <div className="controls">
          <div className="control">
            <label>Difficulty</label>
            <select
              value={difficulty}
              onChange={(e) => setDifficulty(e.target.value)}
            >
              <option value="easy">Easy</option>
              <option value="medium">Medium</option>
              <option value="hard">Hard</option>
            </select>
          </div>

          <div className="control">
            <label>Puzzles</label>
            <input
              type="number"
              min="1"
              max="50"
              value={count}
              onChange={(e) => setCount(e.target.value)}
            />
          </div>

          <button
            onClick={generateBook}
            disabled={loading}
            className="generate-btn"
          >
            <FaGift />
            {loading ? "Generating..." : "Generate Puzzle"}
          </button>
        </div>

        {status && <p className="status">{status}</p>}
      </div>

      {pdfUrl && (
        <div className="preview-container">
          <h3>
            <FaFilePdf /> Live Preview
          </h3>
          <iframe
            src={pdfUrl}
            title="Puzzle PDF Preview"
            className="pdf-preview"
          ></iframe>

          <button className="download-btn" onClick={downloadPDF}>
            <FaDownload /> Download PDF
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
