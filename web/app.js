const $ = id => document.getElementById(id);
const colors = ['#46cde1','#f1d34d','#b970e2','#64d68b','#ee6970','#6b9ceb','#f4a457'];
const names = ['I','O','T','S','Z','J','L'];
const shapes = [[[0,0],[1,0],[2,0],[3,0]],[[0,0],[1,0],[0,1],[1,1]],[[0,0],[1,0],[2,0],[1,1]],[[0,0],[1,0],[1,1],[2,1]],[[0,1],[1,1],[1,0],[2,0]],[[0,1],[0,0],[1,0],[2,0]],[[2,1],[0,0],[1,0],[2,0]]];
let models = [], gameId = null, state = null, playing = false, busy = false, activeCandidate = 0, policyId = null;
let animationToken = 0, loadingGame = false, policyEpoch = null, policyScore = null;
const percent = (value, digits=1) => Number.isFinite(value) ? (value * 100).toFixed(digits) + '%' : '—';
const architectureLabel = value => String(value ?? '').split(':').pop().replace(/Policy$/, '');

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `요청 실패 (${response.status})`);
  return data;
}
function showError(error) { $('error').textContent = error.message; $('error').hidden = false; pause(); $('status').textContent='오류'; }
function setBusy(value) { busy = value; ['reset','model','seed','limit'].forEach(id => $(id).disabled = value); $('step').disabled=value||!state||state.game_over; $('play').disabled=loadingGame||!state||state.game_over; }
function pause() { playing = false; $('play').textContent = '▶ 재생'; $('play').setAttribute('aria-pressed','false'); }

function tile(ctx, x, y, size, color, ghost=false) {
  if (ghost) {ctx.strokeStyle = color;ctx.lineWidth = 1.4;ctx.strokeRect(x+3,y+3,size-6,size-6);ctx.fillStyle = color+'22';ctx.fillRect(x+3,y+3,size-6,size-6);return;}
  ctx.fillStyle = color;ctx.fillRect(x+1,y+1,size-2,size-2);
  ctx.fillStyle = '#ffffff28';ctx.fillRect(x+2,y+2,size-4,3);ctx.fillRect(x+2,y+2,2,size-4);
  ctx.fillStyle = '#00000038';ctx.fillRect(x+2,y+size-5,size-4,3);ctx.fillRect(x+size-4,y+2,2,size-4);
}
function drawBoard(board, ghost=null, falling=null) {
  const canvas=$('board'), ctx=canvas.getContext('2d'), size=canvas.width/10;
  ctx.fillStyle='#06090e';ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.strokeStyle='#18212c';ctx.lineWidth=.6;
  for(let x=0;x<=10;x++){ctx.beginPath();ctx.moveTo(x*size,0);ctx.lineTo(x*size,canvas.height);ctx.stroke();}
  for(let y=0;y<=20;y++){ctx.beginPath();ctx.moveTo(0,y*size);ctx.lineTo(canvas.width,y*size);ctx.stroke();}
  for(let y=0;y<20;y++) for(let x=0;x<10;x++) if(board[y][x]) tile(ctx,x*size,(19-y)*size,size,colors[board[y][x]-1]||'#8d9aaa');
  if(ghost) for(const [x,y] of ghost.cells) if(y<20&&y>=0) tile(ctx,x*size,(19-y)*size,size,colors[names.indexOf(ghost.piece)],true);
  if(falling) for(const [x,y] of falling.cells) if(y<20&&y>-1) tile(ctx,x*size,(19-y)*size,size,colors[names.indexOf(falling.piece)]);
}
function mini(canvas, piece) {
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,canvas.width,canvas.height);
  if(piece===7 || piece===undefined)return;
  const cells=shapes[piece], size=18, width=Math.max(...cells.map(c=>c[0]))+1, height=Math.max(...cells.map(c=>c[1]))+1;
  for(const [x,y] of cells) tile(ctx,(canvas.width-width*size)/2+x*size,(canvas.height-height*size)/2+(height-1-y)*size,size,colors[piece]);
}
function drawCandidates() {
  const root=$('candidates');root.replaceChildren();
  if(!state.candidates.length){root.textContent='게임이 종료되었습니다.';return;}
  state.candidates.forEach((candidate,index)=>{
    const button=document.createElement('button');button.className='candidate'+(index===activeCandidate?' active':'');button.setAttribute('aria-pressed',String(index===activeCandidate));
    const rank=document.createElement('span');rank.className='rank';rank.textContent=String(index+1).padStart(2,'0');
    const chip=document.createElement('span');chip.className='piece-chip';chip.textContent=candidate.piece;chip.style.setProperty('--piece',colors[names.indexOf(candidate.piece)]);
    const text=document.createElement('span');text.className='candidate-text';text.textContent=`${candidate.piece} · ${candidate.hold_used?'홀드 사용':'현재 피스'}`;
    const sub=document.createElement('small');sub.textContent=`${candidate.physical_x+1}열 · ${candidate.rotation*90}° · ${candidate.lines}라인 · 공격 ${candidate.attack}`;text.append(sub);
    const probability=document.createElement('span');probability.className='probability';probability.textContent=Number.isFinite(candidate.probability)?percent(candidate.probability):'점수 기반';
    button.append(rank,chip,text,probability);button.onclick=()=>{activeCandidate=index;drawCandidates();drawBoard(state.board,state.candidates[index]);};root.append(button);
  });
}
function renderState() {
  if(!state)return;
  drawBoard(state.board,state.candidates[activeCandidate]);mini($('hold'),state.hold_piece);
  $('queue').replaceChildren(...state.next_queue.map(piece=>{const canvas=document.createElement('canvas');canvas.width=80;canvas.height=68;canvas.setAttribute('aria-label',names[piece]);mini(canvas,piece);return canvas;}));
  ['pieces','lines','attack'].forEach(id=>$(id).textContent=state[id]);$('app').textContent=state.attack_per_piece.toFixed(2);$('game-count').textContent=`${state.pieces} / ${state.piece_limit}`;
  const term={piece_limit:'피스 제한에 도달했습니다',blocked_spawn:'피스를 소환할 수 없습니다',lock_out:'보드 상단에서 종료되었습니다'};
  $('game-overlay').hidden=!state.game_over;$('game-overlay').textContent=term[state.termination]||'';
  $('status').textContent=state.game_over?'게임 종료':playing?'AI 플레이 중':'일시정지';
  $('hidden-rows').hidden=state.height<=20;$('hidden-rows').textContent=`상단 ${state.height-20}행`;
  const last=state.last_move;$('last-action').textContent=last?`${last.piece} · ${last.hold_used?'홀드 · ':''}${last.lines}라인 클리어 · 공격 ${last.attack}`:'아직 배치하지 않았습니다';
  drawCandidates();if(state.game_over)pause();
}
function renderMetrics() {
  const model=models.find(row=>row.id===policyId)||models.find(row=>row.id===$('model').value);
  $('validation').textContent=percent(policyScore??model?.validation_top1,2);$('test').textContent=percent(model?.test_top1,2);
  const statuses={training:'학습 진행 중',early_stopping:'조기 종료',target_epochs:'목표 epoch 완료',interrupted:'학습 중단',ensemble_selection:'validation 앙상블',residual_scale_selection:'보정 강도 선택 완료',retrieval_selection:'검색 혼합 비중 선택 완료',tree_ranking_selection:'트리 수 선택 완료'};
  const stage=model?.method==='validation_ensemble'?'validation에서 가중치 선택':model?.method==='validation_retrieval'?'TRAIN 착수 메모리 · validation에서 검색 혼합 비중 선택':model?.method==='validation_tree_ranking'?`${model?.epoch} / ${model?.target_epochs}개 트리 · ${statuses[model?.status]||'저장된 실험'}${policyEpoch!==null?` · 재생: ${policyEpoch}개 트리`:''}`:model?.method==='validation_residual_scale'?`validation에서 보정 강도 선택${policyEpoch!==null?` · 재생: epoch ${policyEpoch}`:''}`:`${model?.epoch} / ${model?.target_epochs} epoch · ${statuses[model?.status]||'저장된 실험'}${policyEpoch!==null?` · 재생: epoch ${policyEpoch}`:''}`;
  const population=model?.training_population==='opponents'?' · 학습: 상대 플레이어 · Validation: 5han':model?.training_population==='archive_players'?' · 학습: 다른 플레이어 · Validation: 5han':'';
  $('training-status').textContent=model?`${stage}${population}${model.test_top1===null?' · test 평가 대기':''}`:'휴리스틱은 학습 정확도를 표시하지 않습니다.';
  const history=model?.history||[], width=310,height=130,left=27,top=6,bottom=110,maxEpoch=Math.max(1,model?.target_epochs||history.length);
  const x=e=>left+(width-left-8)*e/maxEpoch,y=a=>bottom-(bottom-top)*a;
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="학습과 validation 정확도">`;
  for(const level of [0,.5,1])svg+=`<line x1="${left}" y1="${y(level)}" x2="${width}" y2="${y(level)}" stroke="#243143"/><text x="0" y="${y(level)+3}" fill="#768ba4" font-size="8">${Math.round(level*100)}%</text>`;
  svg+=`<line x1="${left}" y1="${y(.85)}" x2="${width}" y2="${y(.85)}" stroke="#607765" stroke-dasharray="3 4"/><text x="${width-38}" y="${y(.85)-4}" fill="#8da995" font-size="8">목표 85%</text>`;
  for(const [key,color] of [['train_top1','#6679ad'],['validation_top1','#63b4ff']])if(history.length)svg+=`<polyline fill="none" stroke="${color}" stroke-width="1.8" points="${history.map(row=>`${x(row.epoch)},${y(row[key])}`).join(' ')}"/>`;
  svg+=`<text x="${left}" y="127" fill="#768ba4" font-size="8">0</text><text x="${width-38}" y="127" fill="#768ba4" font-size="8">${maxEpoch} ${model?.method==='validation_tree_ranking'?'트리':'ep'}</text></svg>`;$('curve').innerHTML=svg;
  $('experiments').replaceChildren(...models.map(row=>{const tr=document.createElement('tr');for(const value of [row.name,architectureLabel(row.model),['validation_ensemble','validation_residual_scale','validation_retrieval'].includes(row.method)?'—':`${row.epoch} / ${row.target_epochs}${row.method==='validation_tree_ranking'?' 트리':''}`,percent(row.validation_top1,2),percent(row.test_top1,2),statuses[row.status]||'준비 중']){const td=document.createElement('td');td.textContent=value;tr.append(td);}if(row.training)tr.lastChild.className='running';return tr;}));
}
async function refreshModels() {
  const result=await api('/api/models');models=result.models;const select=$('model'),previous=select.value;
  const available=models.filter(row=>row.available);select.replaceChildren(...available.map(row=>{const option=document.createElement('option');option.value=row.id;option.textContent=`${architectureLabel(row.model)} · ${row.name}`;return option;}));
  const heuristic=document.createElement('option');heuristic.value='heuristic';heuristic.textContent='휴리스틱 · 비교 기준';select.append(heuristic);
  if([...select.options].some(option=>option.value===previous))select.value=previous;
  renderMetrics();
}
async function newGame() {
  if(busy)return;pause();animationToken++;loadingGame=true;setBusy(true);$('error').hidden=true;$('status').textContent='새 게임을 준비하는 중';
  try{const result=await api('/api/games',{checkpoint:$('model').value,seed:Number($('seed').value),max_pieces:Number($('limit').value)});gameId=result.game_id;policyId=result.model.id;policyEpoch=result.model.method==='validation_ensemble'?null:result.model.checkpoint_epoch??null;policyScore=result.model.checkpoint_top1??null;state=result.state;activeCandidate=0;$('policy-label').textContent=`${architectureLabel(result.model.model)} · ${result.model.name}${policyEpoch!==null?(result.model.method==='validation_tree_ranking'?` · ${policyEpoch}개 트리`:` · epoch ${policyEpoch}`):''}`;renderState();renderMetrics();}
  catch(error){showError(error);}finally{loadingGame=false;setBusy(false);}
}
async function animateMove(next) {
  const move=next.last_move;if(!move)return;
  const token=++animationToken,duration=Math.min(280,350/Number($('speed').value)),start=performance.now(),minY=Math.min(...move.cells.map(cell=>cell[1])),offset=Math.max(0,20-minY);
  await new Promise(resolve=>{function frame(now){if(token!==animationToken){resolve();return;}const progress=Math.min(1,(now-start)/duration);drawBoard(move.before_board,null,{piece:move.piece,cells:move.cells.map(([x,y])=>[x,y+offset*(1-progress)**2])});if(progress<1)requestAnimationFrame(frame);else resolve();}requestAnimationFrame(frame);});
}
async function advance() {
  if(busy||!gameId||state.game_over)return;setBusy(true);
  try{const result=await api(`/api/games/${gameId}/step`,{});await animateMove(result.state);state=result.state;activeCandidate=0;renderState();}
  catch(error){showError(error);}finally{setBusy(false);}
}
$('reset').onclick=newGame;$('model').onchange=newGame;
$('step').onclick=()=>{pause();advance();};
$('play').onclick=()=>{if(playing){pause();renderState();return;}if(!state||state.game_over)return;playing=true;$('play').textContent='Ⅱ 일시정지';$('play').setAttribute('aria-pressed','true');$('status').textContent='AI 플레이 중';};
let lastStep=0;
function tick(now){if(playing&&!busy&&now-lastStep>=1000/Number($('speed').value)){lastStep=now;advance();}requestAnimationFrame(tick);}requestAnimationFrame(tick);
try{await refreshModels();await newGame();}catch(error){showError(error);}
setInterval(()=>refreshModels().catch(showError),5000);
