import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,readdirSync,rmSync} from 'node:fs';
import {join} from 'node:path';

export async function checkV4({call,run,until,dir}){
  const click=id=>run(`document.querySelector('#${id}').click()`);
  const episode=n=>`document.querySelector('#status').textContent.includes('已训练 ${n} 局')`;
  async function page(key){
    await run(`document.querySelector('nav a[href="#${key}"]').click()`);
    await until(`!document.querySelector('[data-page=${key}]').hidden && document.querySelector('nav a[aria-current="page"]')?.hash==='#${key}'`);
  }
  await call('Emulation.setDeviceMetricsOverride',{width:1200,height:800,deviceScaleFactor:1,mobile:false});
  await until('innerWidth===1200');
  assert.ok(await run(`(()=>{const rail=document.querySelector('.rail'),links=rail.querySelectorAll('a');
    return location.pathname==='/' && links.length===4 && links[0].hash==='#model' && links[0].getAttribute('aria-current')==='page' &&
      rail.getBoundingClientRect().right<=document.querySelector('main').getBoundingClientRect().left &&
      links[0].getBoundingClientRect().bottom<=links[1].getBoundingClientRect().top})()`));
  await run("const h=document.querySelector('#heads');h.value=5;h.dispatchEvent(new Event('input'))");
  assert.ok(await run("document.querySelector('#fresh').disabled && document.querySelector('#preview').textContent.includes('整除')"));
  await run("const p=document.querySelector('#preset');p.value='compare';p.dispatchEvent(new Event('change'))");
  assert.ok(await run("document.querySelector('#preview').textContent.replaceAll(',','').includes('270305') && document.querySelector('#status').textContent.replaceAll(',','').includes('204769')"));
  await click('fresh');
  await until("document.querySelector('#status').textContent.replaceAll(',','').includes('270305 参数')");
  await page('train');
  const builtin=Math.min(8,await run('navigator.hardwareConcurrency')||2);
  assert.ok(await run(`document.querySelector('#perfState').textContent.includes('${builtin} 路 / 每批 ${2*builtin} 局')`));
  assert.ok(await run("['ascension','cap','lr','gamma'].every(id=>document.getElementById(id).closest('[data-page]').dataset.page==='train')"));
  assert.ok(await run("document.querySelector('#updateMode').value==='full' && document.querySelector('#sampleLimit').disabled"));
  await run(`const mode=document.querySelector('#updateMode'),limit=document.querySelector('#sampleLimit');
    mode.value='sample';mode.dispatchEvent(new Event('change'));
    limit.value=129;limit.dispatchEvent(new Event('input'))`);
  assert.ok(await run("!limit.disabled && document.querySelector('#applyTraining').disabled"));
  await run("limit.value=5;limit.dispatchEvent(new Event('input'));document.querySelector('#applyTraining').click()");
  await until("document.querySelector('#status').textContent.includes('训练配置已应用') && !document.querySelector('#applyTraining').disabled");
  assert.equal(JSON.parse(readFileSync(join(dir,'v4-defaults.json'))).training.samples,5);
  await run("mode.value='full';mode.dispatchEvent(new Event('change'))");
  await run("const c=document.querySelector('#cap');c.value=0;c.dispatchEvent(new Event('input'))");
  assert.ok(await run("document.querySelector('#applyTraining').disabled && !document.querySelector('#fresh').disabled"));
  await run("c.value=10;c.dispatchEvent(new Event('input'));const l=document.querySelector('#lr');l.value='0.0005';l.dispatchEvent(new Event('input'));const g=document.querySelector('#gamma');g.value='0.99';g.dispatchEvent(new Event('input'));document.querySelector('#applyTraining').click()");
  await until("document.querySelector('#status').textContent.includes('上限 10 步') && document.querySelector('#status').textContent.includes('η=0.0005') && document.querySelector('#status').textContent.includes('γ=0.99')");
  await run("document.querySelector('#workers').value=2;document.querySelector('#minibatch').value=4");
  await click('applyPerf');
  await until("document.querySelector('#perfState').textContent.includes('2 路 / 每批 4 局')");
  await click('one');await until(episode(1));
  assert.ok(await run("document.querySelector('#speed').textContent.includes('步/秒') && document.querySelector('#speed').textContent.includes('局/分')"));
  assert.equal(await run("document.querySelectorAll('#trainCurve circle').length"),0);
  assert.ok(await run("document.querySelector('#trainTraceInfo').textContent.includes('当前组 1/100 局')"));
  await page('eval');await click('eval');
  await until("document.querySelector('#evalResult').textContent.includes('固定 8 局') && document.querySelector('#move').textContent.includes('策略概率') && document.querySelector('#bestState').textContent.includes('已更新 best')");
  const saves=join(dir,'checkpoints','v4','rl','default'),latest=join(saves,'latest.json');
  const best=join(saves,readdirSync(saves).find(p=>/^best-.*\.json$/.test(p))),bestBody=readFileSync(best,'utf8'),ck=JSON.parse(bestBody);
  assert.equal(ck.seq,1);assert.equal(ck.settings.minibatch,4);assert.equal(ck.progress.validation[0].n,8);assert.ok(!existsSync(latest));
  assert.deepEqual(await run("[...document.querySelector('#replaySeed').options].map(o=>Number(o.text.split(' ')[0]))"),
    Array.from({length:8},(_,i)=>800000+2*i));
  await run("{const s=document.querySelector('#replaySeed');s.value=7;s.dispatchEvent(new Event('change'))}");
  await until("!document.querySelector('#replaySeed').disabled && document.querySelector('#replaySeed').value==='7'");
  assert.ok(await run("document.querySelector('#replayWhen').textContent.includes('训练 1 局时')"));
  assert.ok(await run(`(()=>{const table=[...document.querySelectorAll('#replayActions tr')];
    return table.length>1 && table.filter(r=>r.classList.contains('replay-chosen')).length===1 &&
      Math.abs(table.reduce((s,r)=>s+Number(r.querySelector('.replay-prob').title.split('：')[1]),0)-1)<1e-12;
  })()`));
  await click('stepNext');assert.equal(await run("document.querySelector('#step').value"),'1');
  await click('stepPrev');assert.equal(await run("document.querySelector('#step').value"),'0');
  assert.ok(await run(`(()=>{const step=document.querySelector('#step');
    for(let i=0;i<=+step.max;i++){step.value=i;step.dispatchEvent(new Event('input'));
      if(document.querySelector('#replayScene .replay-card') &&
        document.querySelector('#replayScene').textContent.includes('能量'))return true}
    return false;
  })()`));
  assert.equal(readFileSync(best,'utf8'),bestBody);
  await click('eval');await until("document.querySelector('#bestState').textContent.includes('保留 best')");
  assert.equal(readFileSync(best,'utf8'),bestBody);
  assert.equal(await run("document.querySelectorAll('#valCurve circle').length"),1);
  await run("document.querySelector('#verifyEvery').value=0;document.querySelector('#applyVerify').click()");
  await until("document.querySelector('#evalSchedule').textContent.includes('已关闭')");

  // Use a valid checkpoint one episode before the boundary rather than training 499 episodes.
  ck.seq=ck.updates=ck.adam.t=499;
  ck.progress.trainTrace={
    points:[
      {start:300,end:399,reward:1.2,floor:8.5,wins:0},
      {start:400,end:499,reward:2.4,floor:14.2,wins:1}
    ],
    pending:null
  };
  await page('train');await run(`(()=>{window.confirm=()=>true;const d=new DataTransfer();d.items.add(new File([${JSON.stringify(JSON.stringify(ck))}],'boundary.json'));const f=document.querySelector('#file');f.files=d.files;f.dispatchEvent(new Event('change'))})()`);
  await until(episode(499));assert.ok(!existsSync(latest));
  mkdirSync(latest); // Reject the atomic replace on the isolated test server.
  await click('go');
  await until(`${episode(500)} && !document.querySelector('#retrySave').hidden && document.querySelector('#saveWarning').textContent.includes('训练已暂停')`);
  assert.ok(await run("document.querySelector('#go').disabled && document.querySelector('#stop').disabled"));
  rmSync(latest,{recursive:true});await click('retrySave');
  await until("document.querySelector('#latestState').textContent.includes('磁盘 latest：第 500 局') && document.querySelector('#retrySave').hidden");
  const latestBody=readFileSync(latest,'utf8'),saved=JSON.parse(latestBody);
  assert.equal(saved.seq,500);assert.equal(saved.adam.t,500);assert.equal(saved.progress.train.at(-1).seq,500);
  assert.equal(saved.progress.validation.at(-1).seq,500);assert.equal(saved.progress.verifyEvery,100);
  await click('one');await until(episode(501));assert.equal(readFileSync(latest,'utf8'),latestBody);
  await click('loadLatest');await until(episode(500));
  assert.equal(await run("document.querySelectorAll('#trainCurve circle').length"),2);
  assert.ok(await run("document.querySelector('#trainTraceInfo').textContent.includes('2 个百局组') && document.querySelector('#trainTraceInfo').textContent.includes('当前组 1/100 局')"));
  await page('eval');assert.equal(await run("document.querySelectorAll('#valCurve circle').length"),2);

  await call('Emulation.setDeviceMetricsOverride',{width:360,height:740,deviceScaleFactor:1,mobile:true});
  await until('innerWidth===360');await page('model');
  assert.ok(await run("document.querySelector('.rail').getBoundingClientRect().bottom<=document.querySelector('main').getBoundingClientRect().top && document.documentElement.scrollWidth<=innerWidth"));
  assert.ok(await run(episode(500)));
  const origin=await run('location.origin');
  const named='rules-warm';
  await call('Page.navigate',{url:`${origin}/?run=${named}#train`});
  const hasNamedPath=`document.querySelector('#runDirectory')?.textContent.includes('/rl/${named}/')`;
  await until(`${hasNamedPath} && ${episode(0)}`);
  assert.equal(await run("document.querySelector('#runName').value"),named);
  const lastRun=join(dir,'checkpoints','v4','.last-run');
  for(let tries=0;tries<100&&(!existsSync(lastRun)||readFileSync(lastRun,'utf8')!==named);tries++){
    await new Promise(resolve=>setTimeout(resolve,20));
  }
  assert.equal(readFileSync(lastRun,'utf8'),named);
  await run('window.confirm=()=>true');
  await click('loadLatest');
  await until("document.querySelector('#status').textContent.includes('还没有此实验的 latest')");
  assert.equal(readFileSync(latest,'utf8'),latestBody);

  await run(`(()=>{const d=new DataTransfer();d.items.add(new File([${JSON.stringify(JSON.stringify(ck))}],'named.json'));
    const f=document.querySelector('#file');f.files=d.files;f.dispatchEvent(new Event('change'))})()`);
  await until(episode(499));
  await click('one');
  const namedPath=`document.querySelector('#latestState').textContent.includes('/rl/${named}/latest.json')`;
  await until(`${episode(500)} && ${namedPath}`);
  const namedDir=join(dir,'checkpoints','v4','rl',named);
  assert.equal(JSON.parse(readFileSync(join(namedDir,'latest.json'),'utf8')).seq,500);
  assert.ok(readdirSync(namedDir).some(p=>/^best-.*\.json$/.test(p)));
  assert.equal(readFileSync(latest,'utf8'),latestBody);
  await click('one');await until(episode(501));
  await click('loadLatest');
  await until(`${episode(500)} && ${namedPath} && !document.querySelector('#loadLatest').disabled`);

  // Both custom intervals hit at 502; the 3-seed result must not compete with the 8-seed best.
  const namedLatest=join(namedDir,'latest.json'),beforeSettings=readFileSync(namedLatest,'utf8');
  const textHas=(id,text)=>`document.querySelector('#${id}').textContent.includes(${JSON.stringify(text)})`;
  async function settings(latestEvery,verifyEvery,verifyCount){
    await page('train');
    await run(`document.querySelector('#latestEvery').value=${latestEvery}`);
    await click('applyLatest');
    await until('!document.querySelector("#applyLatest").disabled');
    await page('eval');
    await run(`document.querySelector('#verifyEvery').value=${verifyEvery};
      document.querySelector('#verifyCount').value=${verifyCount}`);
    await click('applyVerify');
    await until('!document.querySelector("#applyVerify").disabled');
  }
  await page('eval');
  await run("{const s=document.querySelector('#verifyCount');s.value=0;s.dispatchEvent(new Event('input'))}");
  assert.ok(await run("document.querySelector('#applyVerify').disabled"));
  await run("{const s=document.querySelector('#verifyCount');s.value=8;s.dispatchEvent(new Event('input'))}");
  await settings(2,2,3);
  assert.ok(await run(textHas('evalSchedule','第 502 局')));
  assert.ok(await run(textHas('eval','固定 3 种子')));
  assert.equal(await run("document.querySelectorAll('#valCurve circle').length"),0);
  await page('train');
  assert.ok(await run(textHas('latestState','下次刷新：第 502 局')));
  await click('one');await until(episode(501));
  assert.equal(readFileSync(namedLatest,'utf8'),beforeSettings);
  await click('one');await until(`${episode(502)} && ${textHas('latestState','第 502 局')}`);
  const customBody=readFileSync(namedLatest,'utf8'),custom=JSON.parse(customBody);
  assert.deepEqual(custom.progress.validation.map(row=>[row.seq,row.n]),[[1,8],[500,8],[502,3]]);
  assert.equal(await run("document.querySelector('#replaySeed').options.length"),3);
  assert.equal(readdirSync(namedDir).filter(name=>/^best-.*\.json$/.test(name)).length,2);

  await settings(0,0,3);
  assert.ok(await run(textHas('evalSchedule','仅手动验证')));
  await page('train');assert.ok(await run(textHas('latestState','仅手动刷新')));
  await click('one');await until(episode(503));
  await click('one');await until(episode(504));
  assert.equal(readFileSync(namedLatest,'utf8'),customBody);
  await page('eval');assert.ok(await run(textHas('evalResult','第 502 局')));
  await click('eval');await until(textHas('evalResult','第 504 局 · 固定 3 局'));
  await page('train');await click('refreshLatest');
  await until(textHas('latestState','磁盘 latest：第 504 局'));
  const manual=JSON.parse(readFileSync(namedLatest,'utf8'));
  assert.equal(manual.seq,504);assert.equal(manual.progress.latestEvery,0);
  assert.equal(manual.progress.verifyEvery,0);assert.equal(manual.progress.verifyCount,3);
  await settings(20,10,5);
  await page('train');await click('loadLatest');
  await until("document.querySelector('#latestEvery').value==='0' && !document.querySelector('#loadLatest').disabled");
  await page('eval');
  assert.ok(await run("document.querySelector('#verifyEvery').value==='0' && document.querySelector('#verifyCount').value==='3'"));

  await page('rewards');
  const changeReward=value=>run(`{const field=document.querySelector('#reward-14');field.value=${value};
    field.dispatchEvent(new Event('input'))}`);
  await changeReward(101);assert.ok(await run("document.querySelector('#applyRewards').disabled"));
  await changeReward(.05);await click('applyRewards');
  await until(textHas('status','新奖励配方已应用'));
  await page('train');assert.equal(await run("document.querySelectorAll('#trainCurve circle').length"),0);
  assert.ok(await run("document.querySelector('#trainTraceInfo').textContent.includes('当前组 0/100 局')"));
  await click('one');await until(episode(505));
  await page('rewards');assert.ok(await run(textHas('rewardBill','训练第 505 局')));
  await click('rewardDefaults');assert.equal(await run("document.querySelector('#reward-14').value"),'0');
  await click('rewardUndo');assert.equal(await run("document.querySelector('#reward-14').value"),'0.05');
  await page('train');await click('refreshLatest');await until(textHas('latestState','磁盘 latest：第 505 局'));
  assert.equal(JSON.parse(readFileSync(namedLatest,'utf8')).settings.cfg[14],.05);
  await page('eval');await click('eval');await until(textHas('evalResult','第 505 局 · 固定 3 局'));
  await until(textHas('bestState','已更新 best'));
  assert.equal(readdirSync(namedDir).filter(name=>/^best-.*\.json$/.test(name)).length,3);
  await page('rewards');
  const stepped=await run(`(()=>{
    const field=document.querySelector('#reward-14');
    field.value='0.09';
    field.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowUp',bubbles:true,cancelable:true}));
    const first=field.value;
    field.parentElement.querySelector('button').click();
    const second=field.value;
    field.parentElement.querySelectorAll('button')[1].click();
    return [first,second,field.value];
  })()`);
  assert.deepEqual(stepped,['0.10','0.11','0.10']);
  await click('applyRewards');await until(textHas('status','新奖励配方已应用'));
  const defaults=JSON.parse(readFileSync(join(dir,'v4-defaults.json')));
  assert.equal(defaults.reward.display[14],'0.10');
  assert.deepEqual(Object.keys(defaults.network),['shape']);
  assert.deepEqual(defaults.training,{cap:10,ascension:20,lr:0.0005,gamma:0.99,samples:0});
  assert.deepEqual(defaults.validation,{every:10,count:5}); // loading the 0/3 checkpoint did not save those values
  await click('rewardDefaults'); // unapplied draft
  await call('Page.navigate',{url:`${origin}/?run=startup-test#rewards`});
  await until("document.querySelector('#reward-14')?.value==='0.10' && document.querySelector('#one')?.disabled===false");
  assert.ok(await run("document.querySelector('#status').textContent.includes('已训练 0 局') && document.querySelector('#lr').value==='0.0005' && document.querySelector('#gamma').value==='0.99'"));
  console.log('PASS: v4 browser, named checkpoints, precision stepping, applied defaults and checkpoint precedence');
}
