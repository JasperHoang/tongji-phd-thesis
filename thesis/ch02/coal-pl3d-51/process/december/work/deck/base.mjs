import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL, fileURLToPath} from "node:url";
import crypto from "node:crypto";
export const w=path.dirname(fileURLToPath(import.meta.url)), root=path.resolve(w,"../..");
export const ref=String.raw`C:\Users\CJHoang\Documents\Codex\2026-12-13\qin\outputs\Buoyant_Proppant_Placement_EN.pptx`;
export const skill=String.raw`C:/Users/CJHoang/.codex/plugins/cache/openai-primary-runtime/presentations/26.1210.11222/skills/presentations`,rt=String.raw`C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1210-742-0_26.1210.742.0_x64__3k8sg7r9htsxt/dependencies/node`;
process.env.RUNTIME_NODE_MODULES=path.join(rt,'node_modules');
process.env.RUNTIME_PYTHON=path.join(rt,'..','python','python.exe');
process.env.PYTHONUTF8='1';process.env.PYTHONIOENCODING='utf-8';
const A=await import(pathToFileURL(path.join(rt,'node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
export const {PresentationFile,FileBlob}=A;
export const {makeSpeakerNotesParagraphs,finalizePresentation}=await import(pathToFileURL(path.join(skill,"container_tools/artifact_tool_utils.mjs")).href);
export const load=async file=>PresentationFile.importPptx(await FileBlob.load(file));
export const render=async (doc,name,scale=1)=>{
 const slide=doc.slides.getItem(0);const v=await doc.export({slide,format:'png',scale});
 await fs.writeFile(path.join(w,name+'.png'),new Uint8Array(await v.arrayBuffer()));
 await fs.writeFile(path.join(w,name+'.json'),await (await slide.export({format:'layout',detail:'full'})).text());
}
export const hash=async file=>crypto.createHash('sha256').update(await fs.readFile(file)).digest('hex');
if(process.argv.includes('--inspect')){
 const doc=await load(ref), s=doc.slides.getItem(0);
 console.log('Template',s.images.items.map(v=>v.name),s.tables.items.map(t=>t.name),s.shapes.items.map(t=>t.name));
 console.log('remove',typeof s.shapes.items[1].delete,typeof doc.delete,typeof s.images.items[0].delete);
 await render(doc,'template');
}

