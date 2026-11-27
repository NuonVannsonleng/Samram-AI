// Builds report/Final_Report.docx from report/Final_Report.md.
//   cd report/tools && npm install && npm run report
// Then update fields (TOC, lists, captions) and export the PDF with report/tools/export_pdf.ps1 (Microsoft Word).
//
// Supported Markdown: front matter, # / ## / ### headings ({front} = unnumbered front/back matter),
// paragraphs, "- " and "1. " lists (2-space nesting), tables (with a "Table: caption" line above),
// images ![caption](path), **bold**, *italic*, `code`, and [[PENDING ...]] placeholders (highlighted).

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AlignmentType, BorderStyle, Document, Footer, HeadingLevel, ImageRun, LevelFormat, Packer, PageBreak,
  PageNumber, Paragraph, SequentialIdentifier, ShadingType, Table, TableCell, TableOfContents, TableRow,
  TextRun, WidthType,
} from "docx";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPORT = path.resolve(HERE, "..");
const SRC = path.join(REPORT, "Final_Report.md");
const OUT = path.join(REPORT, "Final_Report.docx");

const FONT = "Times New Roman";
const PAGE_W = 11906; // A4 in DXA
const MARGIN = 1440;
const CONTENT_W = PAGE_W - 2 * MARGIN; // 9026 DXA = 6.27 in
const MAX_IMG_PX = 600; // ~6.25 in at 96 dpi
const TEAL = "1F625B";

// ------------------------------------------------------------------ inline formatting
function runs(text, base = {}) {
  const out = [];
  const re = /(\[\[PENDING[^\]]*\]\])|(\*\*[^*]+\*\*)|(\*[^*\s][^*]*\*)|(`[^`]+`)/g;
  let last = 0;
  let m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (m[1]) out.push(new TextRun({ text: t.slice(2, -2), ...base, bold: true, highlight: "yellow" }));
    else if (m[2]) out.push(new TextRun({ text: t.slice(2, -2), ...base, bold: true }));
    else if (m[3]) out.push(new TextRun({ text: t.slice(1, -1), ...base, italics: true }));
    else out.push(new TextRun({ text: t.slice(1, -1), ...base, font: "Consolas", size: 20 }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

// ------------------------------------------------------------------ helpers
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}

function caption(kind, text) {
  return new Paragraph({
    style: "Caption",
    alignment: AlignmentType.CENTER,
    keepNext: kind === "Table",
    children: [new TextRun(`${kind} `), new SequentialIdentifier(kind), ...runs(`: ${text}`)],
  });
}

function table(lines, title) {
  const rows = lines
    .filter((l, i) => i !== 1) // separator row
    .map((l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const ncol = rows[0].length;
  // column widths proportional to content length (bounded), summing to the content width
  const len = Array.from({ length: ncol }, (_, c) => Math.min(40, Math.max(6, ...rows.map((r) => (r[c] ?? "").length))));
  const total = len.reduce((a, b) => a + b, 0);
  const widths = len.map((l) => Math.floor((l / total) * CONTENT_W));
  widths[widths.length - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "94A3B8" };
  const t = new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0,
      cantSplit: true,
      children: r.map((cell, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: "D6F2EC", color: "auto" } : undefined,
        borders: { top: border, bottom: border, left: border, right: border },
        margins: { top: 40, bottom: 40, left: 80, right: 80 },
        children: [new Paragraph({ spacing: { before: 0, after: 0, line: 240 }, children: runs(cell, { size: 20, bold: ri === 0 }) })],
      })),
    })),
  });
  return [...(title ? [caption("Table", title)] : []), t, new Paragraph({ spacing: { after: 120 }, children: [] })];
}

// ------------------------------------------------------------------ parse
const src = fs.readFileSync(SRC, "utf8").replace(/\r\n/g, "\n");
const fm = {};
let body = src;
const fmMatch = src.match(/^---\n([\s\S]*?)\n---\n/);
if (fmMatch) {
  for (const line of fmMatch[1].split("\n")) {
    const m = line.match(/^(\w+):\s*"?(.*?)"?$/);
    if (m) fm[m[1]] = m[2];
  }
  body = src.slice(fmMatch[0].length);
}

const children = [];
let listInstance = 0;

function coverPage() {
  const p = (text, opts = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: opts.after ?? 200 }, children: runs(text, opts.run ?? {}) });
  children.push(
    p(fm.university ?? "", { run: { size: 32, bold: true }, after: 120 }),
    p(fm.department ?? "", { run: { size: 26 }, after: 120 }),
    p(fm.course ?? "", { run: { size: 24, italics: true }, after: 1600 }),
    p(fm.title ?? "", { run: { size: 40, bold: true, color: TEAL }, after: 240 }),
    p(fm.khmer ?? "", { run: { size: 32, font: "Khmer OS" }, after: 1600 }),
    p("Prepared by", { run: { size: 24 }, after: 80 }),
    p(fm.authors ?? "", { run: { size: 24 }, after: 400 }),
    p("Lecturer", { run: { size: 24 }, after: 80 }),
    p(fm.lecturer ?? "", { run: { size: 24 }, after: 400 }),
    p(fm.date ?? "", { run: { size: 24 } }),
  );
}

function frontLists() {
  const h = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun(t)] });
  children.push(
    h("Table of Contents"),
    new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-3" }),
    h("List of Figures"),
    new TableOfContents("List of Figures", { hyperlink: true, captionLabelIncludingNumbers: "Figure" }),
    h("List of Tables"),
    new TableOfContents("List of Tables", { hyperlink: true, captionLabelIncludingNumbers: "Table" }),
  );
}

coverPage();
const lines = body.split("\n");
let i = 0;
let listsInserted = false;
let pendingTableTitle = null;
let para = [];

const flush = () => {
  if (para.length) {
    const text = para.join(" ");
    const align = text.includes("[[PENDING") ? AlignmentType.LEFT : AlignmentType.JUSTIFIED; // long highlighted placeholders stretch badly
    children.push(new Paragraph({ alignment: align, children: runs(text) }));
    para = [];
  }
};

while (i < lines.length) {
  const line = lines[i];
  const t = line.trim();
  if (!t) { flush(); i++; continue; }

  const h = t.match(/^(#{1,3})\s+(.*?)(\s*\{front\})?$/);
  if (h) {
    flush();
    const level = h[1].length;
    const text = h[2];
    if (level === 1 && !listsInserted && text.startsWith("List of Abbreviations")) {
      frontLists();
      listsInserted = true;
    }
    children.push(new Paragraph({
      heading: [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][level - 1],
      pageBreakBefore: level === 1,
      children: [new TextRun(text)],
    }));
    i++;
    continue;
  }

  const tc = t.match(/^Table:\s*(.*)$/);
  if (tc) { flush(); pendingTableTitle = tc[1]; i++; continue; }

  if (t.startsWith("|")) {
    flush();
    const block = [];
    while (i < lines.length && lines[i].trim().startsWith("|")) block.push(lines[i++]);
    children.push(...table(block, pendingTableTitle));
    pendingTableTitle = null;
    continue;
  }

  const img = t.match(/^!\[(.*?)\]\((.*?)\)$/);
  if (img) {
    flush();
    const file = path.join(REPORT, img[2]);
    if (fs.existsSync(file)) {
      const { w, h: hh, data } = pngSize(file);
      const scale = Math.min(1, MAX_IMG_PX / w);
      children.push(new Paragraph({
        alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 },
        children: [new ImageRun({ type: "png", data, transformation: { width: Math.round(w * scale), height: Math.round(hh * scale) } })],
      }));
    } else {
      children.push(new Paragraph({ alignment: AlignmentType.CENTER, children: runs(`[[PENDING: missing figure ${img[2]}]]`) }));
    }
    children.push(caption("Figure", img[1]));
    i++;
    continue;
  }

  const li = line.match(/^(\s*)(-|\d+\.)\s+(.*)$/);
  if (li) {
    flush();
    const numbered = /\d/.test(li[2]);
    const instance = ++listInstance;
    while (i < lines.length) {
      const m = lines[i].match(/^(\s*)(-|\d+\.)\s+(.*)$/);
      if (!m) break;
      const level = Math.min(2, Math.floor(m[1].length / 2));
      const isNum = /\d/.test(m[2]);
      children.push(new Paragraph({
        numbering: { reference: isNum ? "numbers" : "bullets", level, instance: isNum ? instance : undefined },
        spacing: { after: 60 },
        children: runs(m[3]),
      }));
      i++;
    }
    void numbered;
    continue;
  }

  para.push(t);
  i++;
}
flush();

// ------------------------------------------------------------------ document
const heading = (size, before, after) => ({ run: { font: FONT, size, bold: true, color: TEAL }, paragraph: { spacing: { before, after }, keepNext: true, keepLines: true } });
const doc = new Document({
  creator: "Samram AI team",
  title: fm.title,
  features: { updateFields: true },
  styles: {
    default: {
      document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: 360, after: 120 } } },
      heading1: heading(32, 240, 240),
      heading2: heading(28, 240, 120),
      heading3: heading(24, 200, 80),
    },
    paragraphStyles: [
      { id: "Caption", name: "Caption", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 20, italics: true, color: "334155" }, paragraph: { spacing: { before: 60, after: 200, line: 240 } } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [0, 1, 2].map((l) => ({ level: l, format: LevelFormat.BULLET, text: ["•", "◦", "▪"][l], alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720 + 360 * l, hanging: 360 } } } })) },
      { reference: "numbers", levels: [0, 1, 2].map((l) => ({ level: l, format: [LevelFormat.DECIMAL, LevelFormat.LOWER_LETTER, LevelFormat.LOWER_ROMAN][l], text: `%${l + 1}.`, alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720 + 360 * l, hanging: 360 } } } })) },
    ],
  },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 20 })] })] }) },
    children,
  }],
});

void PageBreak;
// drop ZIP folder entries: Word has refused such files when opened through a cloud co-editing service
const { createRequire } = await import("node:module");
const JSZip = createRequire(import.meta.url)("jszip");
const zip = await JSZip.loadAsync(await Packer.toBuffer(doc));
for (const k of Object.keys(zip.files)) if (zip.files[k].dir) delete zip.files[k];
fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
console.log("wrote", OUT);
