import { type DragEvent, useState } from "react";
import { readTrackingLog, type TrackingLog } from "./trackingLog";
import { Workspace } from "./Workspace";

interface Opened {
  log: TrackingLog;
  name: string;
}

export function App() {
  const [opened, setOpened] = useState<Opened>();
  const [videoFile, setVideoFile] = useState<File>();
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

  const openLog = async (file: File) => {
    setError("");
    setStatus(`Reading ${file.name}…`);
    try {
      const log = await readTrackingLog(file);
      setVideoFile(undefined);
      setOpened({ log, name: file.name });
    } catch (problem) {
      setError(`Could not read ${file.name}: ${(problem as Error).message}`);
    }
    setStatus("");
  };

  const onDrop = async (event: DragEvent) => {
    event.preventDefault();
    const files = [...event.dataTransfer.files];
    const log = files.find((file) => file.name.endsWith(".parquet"));
    const video = files.find((file) => file !== log);
    if (log) await openLog(log);
    if (video && (log || opened)) setVideoFile(video);
  };

  return (
    <div onDragOver={(event) => event.preventDefault()} onDrop={onDrop}>
      <header>
        <strong>Traffic viewer</strong>
        <FileButton text="Load tracking log" accept=".parquet" onFile={openLog} />
        <FileButton text="Load video" accept="video/*,.mkv" disabled={!opened} onFile={setVideoFile} />
        <span className="muted">
          {status || (opened && `${opened.name}: ${opened.log.ids.length.toLocaleString("en")} vehicles`)}
          {!status && videoFile && `, ${videoFile.name}`}
        </span>
      </header>
      {error && <p className="error" role="alert">{error}</p>}
      {opened
        ? <Workspace key={opened.name + opened.log.start.length + opened.log.x.length} {...opened} videoFile={videoFile} onError={setError} />
        : <div className="welcome">
            <p>1. Load the tracking log: <code>data/tracks/&lt;video&gt;/trajectories.parquet</code>.</p>
            <p>2. Draw gates across the roads. Counting happens by itself.</p>
            <p>3. Load the video too, if you want to see the vehicles.</p>
            <p className="muted">You can also drop the files here. They stay on this computer.</p>
          </div>}
    </div>
  );
}

export function FileButton({ text, accept, disabled, onFile }: { text: string; accept: string; disabled?: boolean; onFile: (file: File) => void }) {
  return (
    <label className="file">
      <input type="file" accept={accept} disabled={disabled} onChange={(event) => {
        const file = event.target.files?.[0];
        event.target.value = "";  // so the same file can be chosen again
        if (file) onFile(file);
      }} />
      <span>{text}</span>
    </label>
  );
}
