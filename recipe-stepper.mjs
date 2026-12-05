// Step the displayed mantissa, not its binary float: 0.09 -> 0.10 -> 0.11;
// 1.20e-3 -> 1.21e-3. Typed trailing zeros determine the user's precision.
export function stepLastDigit(raw, direction, min, max){
  const [mantissa,exponent]=(raw||'0').toLowerCase().split('e');
  const places=mantissa.split('.')[1]?.length??0;
  const n=BigInt(mantissa.replace('.',''))+BigInt(direction);
  const digits=(n<0n?-n:n).toString().padStart(places+1,'0');
  const next=(n<0n?'-':'')+(places?digits.slice(0,-places)+'.'+digits.slice(-places):digits)+(exponent===undefined?'':'e'+exponent);
  if(min!==''&&Number(next)<Number(min))return raw!==''&&Number(raw)===Number(min)?raw:min;
  if(max!==''&&Number(next)>Number(max))return raw!==''&&Number(raw)===Number(max)?raw:max;
  return next;
}

export function bindRecipeSteppers(section){
  for(const input of section.querySelectorAll('input[type=number][step=any]')){
    const label=input.labels[0],name=label.textContent.trim(),field=document.createElement('span'),box=document.createElement('span');
    // Keep the label associated with the input only, not with either arrow button.
    field.className='recipe-field';box.className='recipe-stepper';label.htmlFor=input.id;
    label.before(field);field.append(label,box);box.append(input);
    function step(direction){
      if(input.disabled||input.readOnly||input.validity.badInput)return;
      const next=stepLastDigit(input.value,direction,input.min,input.max);
      if(next===input.value)return;
      input.value=next;
      for(const type of ['input','change'])input.dispatchEvent(new Event(type,{bubbles:true}));
    }
    input.addEventListener('keydown',e=>{
      if(e.isComposing||!['ArrowUp','ArrowDown'].includes(e.key))return;
      e.preventDefault();step(e.key==='ArrowUp'?1:-1);
    });
    for(const [direction,label,icon] of [[1,'增加','▴'],[-1,'减少','▾']]){
      const b=document.createElement('button');b.type='button';b.tabIndex=-1;b.textContent=icon;
      b.setAttribute('aria-label',name+'：'+label+'一个末位单位');b.title=b.getAttribute('aria-label');
      b.addEventListener('mousedown',e=>{if(e.button===0)e.preventDefault()}); // don't blur a partially edited number
      b.addEventListener('click',()=>{input.focus();step(direction)});box.append(b);
    }
  }
}
