import { useRef, useState } from "react";

interface Props {
  accept: string;
  extensions: string[];
  maxMb: number;
  label: string;
  onFile: (f: File) => void;
  onError: (msg: string) => void;
  disabled?: boolean;
}

/** Drag-and-drop or click-to-choose file input with type and size checks (the server checks again). */
export default function FileDrop({ accept, extensions, maxMb, label, onFile, onError, disabled }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  const take = (f: File | undefined) => {
    if (!f) return;
    const ext = f.name.slice(f.name.lastIndexOf(".")).toLowerCase();
    if (!extensions.includes(ext)) return onError(`Unsupported file type ${ext || "(none)"}. Use ${extensions.join(", ")}.`);
    if (f.size > maxMb * 1024 * 1024) return onError(`The file is ${(f.size / 1048576).toFixed(1)} MB; the limit is ${maxMb} MB.`);
    onFile(f);
  };

  return (
    <div
      role="button"
      tabIndex={0}
      aria-disabled={disabled}
      onClick={() => !disabled && input.current?.click()}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && !disabled && input.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        if (!disabled) take(e.dataTransfer.files[0]);
      }}
      className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-brand-500 ${
        over ? "border-brand-500 bg-brand-50" : "border-slate-300 bg-white hover:border-brand-400"
      } ${disabled ? "cursor-not-allowed opacity-60" : ""}`}
    >
      <svg viewBox="0 0 24 24" className="h-10 w-10 text-brand-500" fill="none" stroke="currentColor" strokeWidth={1.5} aria-hidden>
        <path d="M12 16V4m0 0l-4 4m4-4l4 4M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      <div className="mt-3 font-medium text-slate-800">{label}</div>
      <div className="mt-1 text-sm text-slate-500">
        Drag and drop, or click to choose · {extensions.join(", ")} · max {maxMb} MB
      </div>
      <input
        ref={input}
        type="file"
        accept={accept}
        className="hidden"
        onChange={(e) => {
          take(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
    </div>
  );
}
