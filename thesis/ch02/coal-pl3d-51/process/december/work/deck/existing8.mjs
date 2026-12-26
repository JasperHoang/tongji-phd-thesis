import fs from 'node:fs/promises';
import path from 'node:path';
import {load,render,root,w,skill,hash,PresentationFile,finalizePresentation} from './base.mjs';
const orig=path.join(root,'PL3D_51_20261214','PL3D_Fracture_Geometry_EN.pptx');
const sourceHash=await hash(orig);
const dir=path.join(w,'eight-existing'), stage=path.join(dir,'.codex-finalizer');
await fs.mkdir(stage,{recursive:true});
const doc=await load(orig);
const totalLabels=(doc.slideLayouts?.items??doc.layouts?.items??[]).flatMap(layout=>layout.shapes.items).filter(s=>s.text.toString()==='/1');
if(totalLabels.length!==1||doc.slides.items.length!==2)throw Error('Unexpected slide total');
totalLabels[0].text.replace('/1','/2');
const slide=doc.slides.getItem(0),next=doc.slides.getItem(1);
const image=slide.images.items.find(t=>t.name==='PL3D response at 51 depths');
if(!image||slide.images.items.length!==2||next.images.items.length!==5)throw Error('Unexpected template');
const picture=path.join(root,'work','english51','extra8','projection.png');
const frame=JSON.parse(JSON.stringify(image.frame));
console.log('Image',frame,slide.tables.items.length,next.tables.items.length);
image.replace({blob:await fs.readFile(picture),contentType:'image/png',fit:'contain',alt:'PL3D fracture width, length and height with eight fracture profiles at a common scale.'});
const notes=slide.speakerNotes.text.toString();
if(!notes.includes('The two insets'))throw Error('Check speaker notes '+notes.slice(0,65));
slide.speakerNotes.text=notes.replace('The two insets show the fronts for 2022 m and 2025 m at the same scale.','The eight insets show fracture fronts on the same scale. The lower left group shows 1977, 1989, 1998 and 2013 m. The upper right group shows 2022, 2025, 2049 and 2073 m.');
const candidatePath=path.join(stage,'candidate.pptx');
await (await PresentationFile.exportPptx(doc)).save(candidatePath);
await render(doc,'existing-preview',1.0);
const view2=await next.export({format:'png',scale:.75});
await fs.writeFile(path.join(w,'existing-second.png'),new Uint8Array(await view2.arrayBuffer()));
if(!process.argv.includes('--draft')){
 const finalPath=path.join(root,'PL3D_51_20261214_8例图','PL3D_8_Inset_EN.pptx');
 const fontPolicy={basis:'reference',families:['Arial','Times New Roman'],referencePath:orig,referenceSha256:sourceHash};
 await finalizePresentation({workspaceDir:root,candidatePath,finalPath,
  requestedSlideCount:2,approvedFixedTemplateSlideCount:2,sourceTemplatePath:orig,
  pythonExecutable:process.env.RUNTIME_PYTHON,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--require-native-table-slide','1','--require-native-table-slide','2'],
  requiredNativeTableOwnerSlides:[1,2],requiredNativeChartOwnerSlides:[],fontPolicy,verifyArtifactToolImport:true,
  receiptPath:path.join(stage,'validation.json')});
 console.log(finalPath,sourceHash);
 if(sourceHash!==await hash(orig))throw Error('Concurrent source change');
 await render(await load(finalPath),'existing-export',1.0);
}

