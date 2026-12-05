import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {engine} from './engine.mjs';
import {commit,fresh,save} from './v4/train.mjs';
import {jobFor} from './v4/batch.mjs';
import {runLocal} from './rollouts.mjs';

export async function checkWorkers({run,until,dir,blocked}){
  await run(`const field=id=>document.getElementById(id);window.confirm=()=>true;
    location.hash='train';field('cap').value=24;field('cap').dispatchEvent(new Event('input'));field('applyTraining').click()`);
  await until("field('status').textContent.includes('上限 24 步')");
  await run(`location.hash='train';field('workers').value=8;field('minibatch').value=8;field('applyPerf').click()`);
  await until("field('perfState').textContent.includes('8 路 / 每批 8 局')");
  await run("field('go').click();field('stop').click()");
  await until("field('status').textContent.includes('已训练 8 局') && !field('go').disabled");
  assert.ok(await run(`field('status').textContent.includes('本批 8 局 / ${blocked?1:8} 路')`));
  assert.equal(await run("field('perfState').textContent.includes('重新应用并行设置可重试')"),blocked);
  assert.ok(await run("field('perfState').textContent.includes('已更新 1 次')"));
  await run("field('refreshLatest').click()");await until("field('latestState').textContent.includes('磁盘 latest：第 8 局')");
  const disk=JSON.parse(readFileSync(join(dir,'checkpoints/v4/rl/default/latest.json')));
  const call=await engine(readFileSync(new URL('./sts-public.wasm',import.meta.url)));
  const serial=fresh({...disk.settings,shape:disk.shape});
  const batch=runLocal(call,jobFor(serial,'train'),8,1);
  commit(serial,batch.rows,batch.gradient);
  const expected=save(serial);
  for(const key of ['seq','updates','weights','adam','progress'])assert.deepEqual(disk[key],expected[key]);
  console.log(`PASS: browser 8 workers / batch 8, ${blocked?'missing worker recovered locally':'8 actual lanes'}, exact serial checkpoint`);
}
