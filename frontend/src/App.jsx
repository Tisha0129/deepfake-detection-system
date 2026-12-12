import { useRef, useState } from "react";
import axios from "axios";
import {
  ShieldCheck, UploadCloud, Image as ImageIcon, Video,
  FileCheck2, AlertTriangle, LoaderCircle, RotateCcw,
  ScanFace, Activity, CheckCircle2, XCircle
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export default function App() {
  const [mode, setMode] = useState("video");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const inputRef = useRef(null);

  const accept = mode === "image" ? "image/png,image/jpeg" : "video/mp4,video/quicktime,video/x-msvideo,video/x-matroska";

  function reset() {
    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
  }

  function changeMode(nextMode) {
    setMode(nextMode);
    reset();
  }

  function selectFile(selected) {
    if (!selected) return;
    const isImage = selected.type.startsWith("image/");
    const isVideo = selected.type.startsWith("video/");
    if ((mode === "image" && !isImage) || (mode === "video" && !isVideo)) {
      setError(mode === "image" ? "Please choose a JPG or PNG image." : "Please choose a supported video file.");
      return;
    }
    if (selected.size > 200 * 1024 * 1024) {
      setError("File size must be 200 MB or less.");
      return;
    }
    setError("");
    setResult(null);
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  }

  async function analyze() {
    if (!file) {
      setError("Choose a file before starting analysis.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    const body = new FormData();
    body.append("file", file);
    try {
      const endpoint = mode === "image" ? "/api/predict/image" : "/api/predict/video";
      const response = await axios.post(`${API_BASE}${endpoint}`, body, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 300000
      });
      setResult(response.data);
    } catch (err) {
      const message = err.response?.data?.detail || err.message || "Analysis failed.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }

  const isFake = result?.prediction === "Fake";
  const probability = result ? Math.round(result.fake_probability * 100) : 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#"><span className="brand-icon"><ShieldCheck size={21} /></span> SYNTHETIC<span className="brand-light">MEDIA</span></a>
        <span className="top-note"><span className="live-dot" /> AI FORENSIC SCREENING</span>
      </header>

      <main className="main-content">
        <section className="hero">
          <div className="eyebrow"><span /> MULTIMODAL AI · MEDIA ANALYSIS</div>
          <h1>See beyond what<br /><span>looks real.</span></h1>
          <p className="hero-copy">Screen images and videos for signs of synthetic or manipulated facial media using a trained deep learning model.</p>
        </section>

        <section className="workspace">
          <div className="workspace-heading">
            <div><div className="section-kicker">ANALYSIS WORKSPACE</div><h2>Upload your media</h2></div>
            <span className="secure-label"><ShieldCheck size={14} /> LOCAL API</span>
          </div>

          <div className="mode-tabs">
            <button className={mode === "image" ? "mode-tab active" : "mode-tab"} onClick={() => changeMode("image")}><ImageIcon size={17} /> Image</button>
            <button className={mode === "video" ? "mode-tab active" : "mode-tab"} onClick={() => changeMode("video")}><Video size={17} /> Video</button>
          </div>

          <div className="upload-area">
            {!file ? (
              <button className="dropzone" onClick={() => inputRef.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); selectFile(e.dataTransfer.files?.[0]); }}>
                <span className="upload-icon"><UploadCloud size={27} /></span>
                <strong>Drop your {mode} here</strong>
                <span className="muted">or <u>browse files</u> from your device</span>
                <span className="file-types">{mode === "image" ? "JPG · JPEG · PNG" : "MP4 · MOV · AVI · MKV"} &nbsp; MAX 200 MB</span>
              </button>
            ) : (
              <div className="selected-file">
                <div className="preview-box">
                  {mode === "image" ? <img src={preview} alt="Selected upload preview" /> : <video src={preview} controls />}
                </div>
                <div className="file-info"><FileCheck2 size={18} /><div><strong>{file.name}</strong><span>{(file.size / (1024 * 1024)).toFixed(2)} MB · Ready for analysis</span></div></div>
                <button className="text-button" onClick={reset}><RotateCcw size={14} /> Change file</button>
              </div>
            )}
            <input ref={inputRef} type="file" accept={accept} hidden onChange={e => selectFile(e.target.files?.[0])} />
          </div>

          {error && <div className="error-box"><AlertTriangle size={17} /><span>{error}</span></div>}

          <button className="analyze-button" disabled={!file || loading} onClick={analyze}>
            {loading ? <><LoaderCircle className="spin" size={18} /> Analyzing media...</> : <><ScanFace size={18} /> Analyze {mode}</>}
          </button>
          <p className="privacy-note">Your file is processed by the local backend and removed from its temporary upload location after analysis.</p>
        </section>

        {result && (
          <section className="results">
            <div className="section-kicker">ANALYSIS COMPLETE</div>
            <div className="result-heading"><h2>Detection result</h2><span className={isFake ? "status-pill fake" : "status-pill real"}>{isFake ? <XCircle size={14} /> : <CheckCircle2 size={14} />}{result.prediction}</span></div>
            <div className="result-card">
              <div className="score-top"><div><span className="muted">FAKE CLASS PROBABILITY</span><div className="score">{probability}<small>%</small></div></div><Activity size={28} className="score-icon" /></div>
              <div className="meter"><span style={{ width: `${probability}%` }} /></div>
              <div className="meter-labels"><span>0% · Lower fake score</span><span>100% · Higher fake score</span></div>
              <div className="score-grid">
                <div><span>Fake probability</span><strong>{(result.fake_probability * 100).toFixed(2)}%</strong></div>
                <div><span>Real probability</span><strong>{(result.real_probability * 100).toFixed(2)}%</strong></div>
              </div>
              {result.media_type === "video" && <div className="video-stats"><span>Sampled frames <b>{result.sampled_frames}</b></span><span>Faces detected <b>{result.frames_with_detected_faces}</b></span></div>}
              {result.frame_results && <div className="frame-list"><h3>Frame-level analysis</h3>{result.frame_results.map((frame, i) => <div className="frame-row" key={i}><span>Frame {frame.frame_index}</span><span>{frame.timestamp_seconds == null ? "—" : `${frame.timestamp_seconds}s`}</span><span>{frame.face_detected ? frame.prediction : "No face detected"}</span><b>{frame.fake_probability == null ? "—" : `${(frame.fake_probability * 100).toFixed(1)}%`}</b></div>)}</div>}
            </div>
            <div className="caveat"><AlertTriangle size={16} /><span>{result.caveat}</span></div>
          </section>
        )}

        <section className="method-note">
          <div className="method-icon"><ScanFace size={20} /></div>
          <div><strong>How the analysis works</strong><p>Face detection and preprocessing are followed by ResNet18 classification. For videos, the system samples up to 10 frames and averages the fake-class probabilities of frames where a face is detected.</p></div>
        </section>
      </main>
      <footer><span>© 2026 · SYNTHETIC MEDIA DETECTION</span><span>AI-assisted analysis · Not a forensic certification</span></footer>
    </div>
  );
}
