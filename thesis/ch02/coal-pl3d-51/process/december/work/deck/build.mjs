import fs from 'node:fs/promises';
import path from 'node:path';
import {load,render,ref,root,w,skill,hash,PresentationFile,makeSpeakerNotesParagraphs,finalizePresentation} from './base.mjs';
const proof=process.argv.includes('--test');
const eight=process.argv.includes('--eight');
if(eight&&proof)throw Error('Eight-inset figure uses released data only');
const input=path.join(root,'work',proof?'english51test':'english51');
const values=JSON.parse(await fs.readFile(path.join(input,'source.json'),'utf8'));
const settings=JSON.parse(await fs.readFile(path.join(input,'settings.json'),'utf8'));
const dir=path.join(w,proof?'layout-proof':eight?'eight':'release'), stage=path.join(dir,'.codex-finalizer');
await fs.mkdir(stage,{recursive:true});
const select=[1977,2013,2025,2031,2046,2073].map(d=>values.find(o=>o.depth_m===d));
const maximum=(a,k)=>a.reduce((x,y)=>x[k]>=y[k]?x:y);
const maxL=maximum(values,'L_m'), maxW=maximum(values,'W_mm');
const count=values.filter(t=>t.native_endpoint).length;
const complete=count===51;
if(settings.proof!==proof||values.length!==51||(!proof&&count!==(settings.extra1998?51:50)))throw Error('Incomplete source set');
const slide11=path.join(input,eight?'extra8':'','projection.png'), movie=path.join(input,'profile.gif');
if(eight){
 const audit=JSON.parse(await fs.readFile(path.join(input,'extra8','checks.json'),'utf8'));
 if(!complete||!audit.clear||audit.insets.length!==8||audit.insets.some(v=>v.endpoint_error_m!==0||v.field_sha256!==values.find(a=>a.depth_m===v.depth_m)?.field_sha256))throw Error('Inset check failed');
}
const doc=await load(ref),slide=doc.slides.getItem(0),shapes=slide.shapes.items;
const put=(nm,v,idx=0,newname)=>{
 let a=shapes.filter(s=>s.name===nm)[idx];
 if(!a)throw Error(nm);
 const old=a.text.toString();
 if(old!==v)a.text.replace(old,v);
 if(newname)a.name=newname;
};
put('Section','02  Fracture Modeling and Optimization in Layered Reservoirs');
put('Title','Fracture Geometry at 51 Perforation Depths in Thin Interbedded Coal Seams');
put('Context','PL3D simulations covered perforation depths from 1950 to 2100 m at 3 m intervals. Pumping rates and durations varied.');
put('Panel heading','Fracture Width, Length and Height by Perforation Depth');
put('Panel heading','Fracture Profiles and Results for Six Additional Depths',1);
put('Transport caption','The longest fracture measured '+maxL.L_m.toFixed(1)+' m at '+maxL.depth_m+' m.',0,'Maximum length');
put('Height control caption','The widest fracture reached '+maxW.W_mm.toFixed(2)+' mm at '+maxW.depth_m+' m.',0,'Peak opening');
const headline=complete?'All 51 cases reached 3.6 m³. Pumping lasted '+Number(maxL.elapsed_s.toFixed(1))+' s at '+maxL.depth_m+' m and '+Number(maxW.elapsed_s.toFixed(1))+' s at '+maxW.depth_m+' m.':'Of the 51 simulations, 50 reached 3.6 m³ of injected fluid. The 1998 m case stopped at 3.526 m³.';
put('Simulation result',proof?'Layout preview. Results are provisional.':headline);
for(const n of [...shapes])if(n.name.startsWith('Case '))n.delete();
const imageSlots=[...slide.images.items];
for(const img of imageSlots.slice(2))img.delete();
async function place(i,file,name,alt,frame){
 const slot=imageSlots[i];
 const blob=await fs.readFile(file);
 slot.replace({blob,contentType:file.endsWith('.gif')?'image/gif':'image/png',fit:'contain',alt});
 slot.name=name;slot.crop={top:0,left:0,bottom:0,right:0};slot.frame=frame;slot.fit='contain';slot.lockAspectRatio=true;
}
await place(0,slide11,'PL3D response at 51 depths','Maximum width profiles against the layered section and length and height at 51 perforation depths.',{left:44.4,top:229.1,width:607.2,height:607.2*322/608});
await place(1,movie,'PL3D depth sequence','Animated fractures at 51 successive perforation depths. The vertical axis gives model depth in metres and the horizontal color scale gives fracture width in millimetres.',{left:682,top:228.2,width:226.4,height:226.4*1320/920});
const layoutData=JSON.parse(await (await slide.export({format:'layout',detail:'full'})).text());
for(const old of layoutData.elements.filter(x=>x.id.startsWith('tb/')))doc.delete(old.id);
if(slide.tables.items.length)throw Error('old table');
const tableData=[['Depth\n(m)','Length\n(m)','Height\n(m)','Peak width\n(mm)'],...select.map(r=>[String(r.depth_m),r.L_m.toFixed(1),r.H_m.toFixed(1),r.W_mm.toFixed(2)])];
const table=slide.tables.add({rows:7,columns:4,left:915,top:241,width:315,height:292,columnWidths:[68,74,72,101],values:tableData});
table.name='Fracture dimensions at the six resumed depths';
table.styleOptions={headerRow:false,firstColumn:false,bandedRows:false,bandedColumns:false,totalRow:false};
table.borders.assign({style:'solid',fill:'#D9DCE1',width:2/3});
for(let r=0;r<7;r++){
 table.rows[r].height=r?39:58;
 for(let c=0;c<4;c++){
  const cell=table.getCell(r,c);cell.fill=r===0?'#1D4E89':r%2===1?'#FFFFFF':'#F3F4F6';
  cell.anchor='center';cell.margins={top:1,bottom:1,left:1,right:r>0&&c>0?12:1};
  cell.text.style={typeface:'Arial',fontSize:r?'14pt':'12.5pt',bold:!r,color:r?'#1A1A1A':'#FFFFFF',alignment:r&&c>0?'right':'center',verticalAlignment:'middle',autoFit:'none',wrap:'square'};
 }
}
const cues=[
 'Each frame is a separate planar three-dimensional (PL3D) simulation. The animation scans perforation depth in 3 m increments. The camera follows the perforation at a fixed scale. The black dot marks the injection point.',
 'The left panel shows rock layers and maximum cell-average opening at each depth. All width colors span 0 to '+settings.width_limit_mm+' mm. The outline follows the computed fracture front. The lower plot compares fracture length with height. Open symbols mark the retained state at 1998 m. The two insets show the fronts for 2022 m and 2025 m at the same scale.',
 'For the six resumed cases, the table reports the largest horizontal and vertical spans calculated from the filled fractions of the grid cells. Peak width is the maximum cell-average opening.',
 'Injected volume excludes the initial fracture. The 1998 m case retains its last accepted state. Each simulation follows its historical pumping schedule, including accelerated stages. The differences in fracture geometry cannot be attributed to perforation depth alone.'
];
if(complete){
 cues[1]=cues[1].replace(' Open symbols mark the retained state at 1998 m.','');
 cues[3]=cues[3].replace('The 1998 m case retains its last accepted state.','We also continued the 1998 m case from its archived 3.526 m³ state to 3.600 m³.');
 cues.push('At '+maxL.depth_m+' m, the final pumping rate was '+Number(maxL.final_rate_m3_min.toFixed(1))+' m³/min. At '+maxW.depth_m+' m, the accelerated final stage used '+Number(maxW.final_rate_m3_min.toFixed(1))+' m³/min. The accelerated rates reflect the historical numerical runs and do not represent proposed field treatments.');
}
if(eight)cues[1]=cues[1].replace('The two insets show the fronts for 2022 m and 2025 m at the same scale.','The eight insets use the same scale. The lower left group shows the fractures at 1977, 1989, 1998 and 2013 m. The upper right group shows those at 2022, 2025, 2049 and 2073 m.');
slide.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources:['IJCST conference presentation on thin interbedded coal seams, slide 11. The table lists the six perforation depths omitted from the earlier 45-case figure.','PL3D depth series, source.csv and checks.json. The animation and the table use the same accepted state at each depth.']});
const candidatePath=path.join(stage,'candidate.pptx');
await (await PresentationFile.exportPptx(doc)).save(candidatePath);
await render(doc,proof?'trial':eight?'eight-stage':'release-stage',1.125);
await fs.writeFile(path.join(dir,'table.json'),JSON.stringify(tableData));
if(!process.argv.includes('--draft')){
 const finalPath=proof?path.join(dir,'outputs','layout.pptx'):eight?path.join(root,'PL3D_51_20261214_8例图','PL3D_Fracture_Geometry_8_EN.pptx'):path.join(root,'PL3D_51_20261214','PL3D_Fracture_Geometry_EN.pptx');
 await fs.mkdir(path.dirname(finalPath),{recursive:true});
 const fontPolicy={basis:'reference',families:['Arial','Times New Roman'],referencePath:ref,referenceSha256:await hash(ref)};
 const result=await finalizePresentation({workspaceDir:root,candidatePath,finalPath,
  requestedSlideCount:1,approvedFixedTemplateSlideCount:1,sourceTemplatePath:ref,
  pythonExecutable:process.env.RUNTIME_PYTHON,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--require-native-table-slide','1'],
  requiredNativeTableOwnerSlides:[1],requiredNativeChartOwnerSlides:[],fontPolicy,verifyArtifactToolImport:true,
  receiptPath:path.join(stage,'validation.json')});
 console.log(finalPath,JSON.stringify(result).slice(0,120));
 await render(await load(finalPath),proof?'trial-export':eight?'eight-export':'release-export',1.25);
}



