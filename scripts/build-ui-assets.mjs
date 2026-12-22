import { copyFile, writeFile } from "node:fs/promises";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  ArrowLeft, ChartNoAxesColumn, CircleCheck, Cpu, FileCheck, Fingerprint,
  History, Image, Images, LockKeyhole, LogOut, ScanFace, ScanLine,
  Search, ShieldCheck, SlidersHorizontal, UploadCloud, Vault, Zap,
} from "lucide-react";

// Flask can render the icons in the first response, before WebGL starts.
const icons = {
  ArrowLeft, ChartNoAxesColumn, CircleCheck, Cpu, FileCheck, Fingerprint,
  History, Image, Images, LockKeyhole, LogOut, ScanFace, ScanLine,
  Search, ShieldCheck, SlidersHorizontal, UploadCloud, Vault, Zap,
};
const symbols = Object.entries(icons).map(([id, Icon]) =>
  createElement("symbol", { id, key: id, viewBox: "0 0 24 24" },
    createElement(Icon, { strokeWidth: 1.8 }))
);
const sprite = createElement("svg", { xmlns: "http://www.w3.org/2000/svg" }, ...symbols);
await writeFile("static/icons.svg", renderToStaticMarkup(sprite));
const fontDir = "node_modules/@fontsource-variable/manrope";
await copyFile(`${fontDir}/files/manrope-latin-wght-normal.woff2`, "static/manrope.woff2");
await copyFile(`${fontDir}/LICENSE`, "static/manrope-license.txt");
