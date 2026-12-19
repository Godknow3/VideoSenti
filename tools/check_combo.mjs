// 用非极大值抑制（NMS）保留的边界候选，独立复核时长惩罚对定位精度的影响。
// 运行命令 node tools/check_combo.mjs path/to/gt.json path/to/rescore_val_.../validation
import { readFileSync } from "node:fs";
import { join } from "node:path";

function replay(db, protocol, boundary, scores) {
  const ids = protocol.validation_ids;
  const levels = [.10,.15,.20,.25,.30];
  if (ids.length !== 40 || new Set(ids).size !== 40 ||
      Object.keys(boundary.results).length !== 40) throw Error("Unexpected split");
  const ap = [[], []];
  let count = 0, changed = 0, references = 0;
  for (const label of ["n", "p"]) {
    const predictions = [];
    let total = 0;
    for (const id of ids) {
      const segments = db[id].annotations.filter(x=>x.label===label).map(x=>x.segment.map(Number));
      total += segments.length;
      for (const row of boundary.results[id]) {
        if (row.label !== label) continue;
        const [startTime, endTime] = row.segment;
        const penalty = .1 * Math.log(Math.max(1,(endTime-startTime)/15));
        const overlaps = segments.map(([refStart, refEnd], index) => {
          const intersection = Math.max(0, Math.min(refEnd, endTime) - Math.max(refStart, startTime));
          const union = Math.max(refEnd, endTime) - Math.min(refStart, startTime);
          return {index, tiou: intersection / union};
        }).sort((a, b) => b.tiou - a.tiou || b.index - a.index);
        predictions.push({id, overlaps, values:[row.score,row.score-penalty]});
        count++;
        if (penalty>0) changed++;
      }
    }
    references += total;
    for (let mode=0;mode<2;mode++) {
      const ranked = predictions.slice().sort((a,b)=>b.values[mode]-a.values[mode]);
      ap[mode].push(levels.map(level=>{
        const matched = new Set();
        const precision = [];
        for (const [rank, row] of ranked.entries()) {
          const best = row.overlaps.find(item => item.tiou >= level && !matched.has(row.id+'/'+item.index));
          if (best) {
            matched.add(row.id+'/'+best.index);
            precision.push(matched.size/(rank+1));
          }
        }
        // 从低分到高分取精确率上界，累加后按标注总数归一化。
        let peak=0, area=0;
        for(let i=precision.length-1;i>=0;i--){
          peak=Math.max(peak,precision[i]);
          area+=peak;
        }
        return area/total;
      }));
    }
  }
  function summarize([neg,pos]){
    const map=neg.map((x,i)=>(x+pos[i])/2);
    return [map.reduce((s,x)=>s+x,0)/map.length,...map];
  }
  const original=summarize(ap[0]), combined=summarize(ap[1]);
  if(original.some((x,i)=>Math.abs(x-scores.scores.boundary[i])>1e-10))
    throw Error("Boundary AP mismatch");
  return {group:protocol.group,step:protocol.meta.step,weight:protocol.weights.sha256,
    videos:ids.length,references,count,changed,levels,original,combined,
    combined_AP:{negative:ap[1][0],positive:ap[1][1]}};
}

const [gtPath, root] = process.argv.slice(2);
const read = p => JSON.parse(readFileSync(p, "utf8"));
const db = read(gtPath).database;
const results = Array.from("ABC", group => {
  const input = name => read(join(root, group, name+".json"));
  return replay(db, input("protocol"), input("boundary"), input("scores"));
});
console.log(JSON.stringify(results,null,2));
