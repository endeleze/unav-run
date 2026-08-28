#!/usr/bin/env python3
"""UNav Localization Dashboard: SP vs MASt3R comparison + production stats."""
import http.server, json, os, urllib.parse
COMP_DIR = '/home/unav/Desktop/unav-run/web/comparisons'
PORT = 8080
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>UNav Localization Dashboard</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0f172a;color:#e2e8f0}
.header{background:#1e293b;padding:10px 20px;border-bottom:1px solid #334155}
.header h1{font-size:16px;color:#f8fafc;margin-bottom:6px}
.header .stats{display:flex;gap:16px;font-size:12px;flex-wrap:wrap}
.stat-box{padding:4px 12px;border-radius:6px;font-weight:600}
.stat-box.pre{background:#7f1d1d;color:#fca5a5}
.stat-box.post{background:#064e3b;color:#6ee7b7}
.stat-box.total{background:#1e3a5f;color:#93c5fd}
.filter-bar{background:#1e293b;padding:6px 20px;border-bottom:1px solid #334155;display:flex;gap:8px;align-items:center;font-size:11px}
.filter-btn{padding:3px 10px;border-radius:12px;border:1px solid #475569;background:#334155;color:#cbd5e1;font-size:11px;cursor:pointer}
.filter-btn:hover{background:#475569}
.filter-btn.active{background:#0d9488;border-color:#14b8a6;color:#fff}
.container{display:flex;height:calc(100vh - 96px)}
.sidebar{width:310px;background:#1e293b;border-right:1px solid #334155;overflow-y:auto;flex-shrink:0}
.sidebar-item{padding:6px 10px;border-bottom:1px solid #0f172a;cursor:pointer;border-left:3px solid transparent;font-size:11px}
.sidebar-item:hover{background:#334155}
.sidebar-item.active{background:#0f766e;border-left-color:#5eead4}
.sidebar-item .trial{font-size:9px;color:#64748b;font-family:monospace}
.sidebar-item.active .trial{color:#a7f3d0}
.sidebar-item .qlabel{font-size:12px;font-weight:600}
.sidebar-item .status{display:flex;gap:6px;margin-top:1px;flex-wrap:wrap}
.sidebar-item .tag{font-size:9px;padding:1px 5px;border-radius:3px}
.tag.pre-tag{background:#7f1d1d;color:#fca5a5}
.tag.post-tag{background:#064e3b;color:#6ee7b7}
.fail{color:#ef4444} .ok{color:#10b981} .cyan{color:#22d3ee}
.main{flex:1;display:flex;flex-direction:column;overflow:hidden}
.step-bar{background:#1e293b;padding:5px 14px;border-bottom:1px solid #334155;display:flex;gap:4px;flex-wrap:wrap}
.step-btn{padding:4px 10px;border-radius:6px;border:1px solid #475569;background:#334155;color:#cbd5e1;font-size:11px;cursor:pointer}
.step-btn:hover{background:#475569}
.step-btn.active{background:#0d9488;border-color:#14b8a6;color:#fff;font-weight:600}
.view-area{flex:1;display:flex;overflow:hidden;padding:5px;gap:5px}
.panel{flex:1;display:flex;flex-direction:column;background:#1e293b;border-radius:8px;overflow:hidden;min-width:0}
.panel-hdr{padding:4px 10px;font-weight:700;font-size:11px;text-align:center;border-bottom:1px solid #334155}
.panel-hdr.sp{background:#7f1d1d;color:#fca5a5}
.panel-hdr.pnp{background:#064e3b;color:#6ee7b7}
.panel-hdr.shared{background:#1e3a5f;color:#93c5fd}
.panel-img{flex:1;display:flex;align-items:center;justify-content:center;padding:4px;overflow:hidden}
.panel-img img{max-width:100%;max-height:100%;object-fit:contain;border-radius:4px}
.panel-foot{padding:3px 8px;font-size:9px;color:#94a3b8;text-align:center;border-top:1px solid #334155}
.no-data{display:flex;align-items:center;justify-content:center;flex:1;color:#64748b;font-size:14px;text-align:center;padding:20px}
.timing-bar{background:#1e293b;padding:5px 14px;border-top:1px solid #334155;display:flex;gap:12px;font-size:10px;color:#94a3b8;flex-wrap:wrap}
.timing-bar .tv{color:#e2e8f0;font-weight:600;font-family:monospace}
</style>
</head>
<body>
<div class="header">
<h1>UNav Localization Dashboard</h1>
<div class="stats" id="stats"></div>
</div>
<div class="filter-bar" id="filterBar">
<span style="color:#94a3b8">Filter:</span>
</div>
<div class="container">
<div class="sidebar" id="sidebar"></div>
<div class="main">
<div class="step-bar" id="stepBar"></div>
<div class="view-area" id="viewArea"></div>
<div class="timing-bar" id="timingBar"></div>
</div>
</div>
<script>
const M=MANIFEST_JSON;
let ci=-1,cs='s1',curFilter='all',filtered=M;
const ST=[
{id:'s1',label:'1. Query'},
{id:'s2',label:'2. Keypoints'},
{id:'s3',label:'3. VPR'},
{id:'s5',label:'4. Matching'},
{id:'s6',label:'5. Floorplan'},
];
function init(){
const pre=M.filter(e=>!e.is_post_mast3r), post=M.filter(e=>e.is_post_mast3r);
const preSP=pre.filter(e=>e.sp_success).length;
const postM=post.filter(e=>e.m_success).length;
document.getElementById('stats').innerHTML=
'<span class="stat-box pre">Pre-MASt3R (SP): '+preSP+'/'+pre.length+' = '+(100*preSP/Math.max(pre.length,1)).toFixed(1)+'%</span>'+
'<span class="stat-box post">Post-MASt3R: '+postM+'/'+post.length+' = '+(100*postM/Math.max(post.length,1)).toFixed(1)+'%</span>'+
'<span class="stat-box total">'+M.length+' total queries</span>';
var fb=document.getElementById('filterBar');
var filters=[['all','All ('+M.length+')'],['post','Post-MASt3R ('+post.length+')'],
['pre','Pre-MASt3R ('+pre.length+')'],['fail','Failed Only'],['compare','Has Comparison']];
for(var fi=0;fi<filters.length;fi++){
(function(k,l){
var b=document.createElement('button');b.className='filter-btn'+(curFilter===k?' active':'');
b.textContent=l;b.setAttribute('data-filter',k);
b.onclick=function(){curFilter=k;applyFilter();};fb.appendChild(b);
})(filters[fi][0],filters[fi][1]);
}
applyFilter();
}
function applyFilter(){
if(curFilter==='all')filtered=M;
else if(curFilter==='post')filtered=M.filter(function(e){return e.is_post_mast3r;});
else if(curFilter==='pre')filtered=M.filter(function(e){return !e.is_post_mast3r;});
else if(curFilter==='fail')filtered=M.filter(function(e){return !e.m_success&&!e.sp_success;});
else if(curFilter==='compare')filtered=M.filter(function(e){return e.has_comparison;});
document.querySelectorAll('.filter-btn').forEach(function(b){
b.classList.toggle('active',b.getAttribute('data-filter')===curFilter);
});
buildSidebar();
if(filtered.length>0)sel(0);
else{ci=-1;document.getElementById('viewArea').innerHTML='<div class="no-data">No queries match filter</div>';}
}
function buildSidebar(){
var sb=document.getElementById('sidebar');sb.innerHTML='';
var lt='';
filtered.forEach(function(e,i){
var d=document.createElement('div');d.className='sidebar-item';d.setAttribute('data-idx',i);
var tag=e.is_post_mast3r?'<span class="tag post-tag">MASt3R</span>':'<span class="tag pre-tag">SP</span>';
var status='';
if(e.has_comparison){
var spT=e.sp_success?'<span class="ok">SP:&#10003;</span>':'<span class="fail">SP:&#10007;</span>';
var mT=e.m_success?'<span class="ok">M3R:&#10003;</span>':'<span class="fail">M3R:&#10007;</span>';
status=spT+' '+mT;
}else{
var ok=e.is_post_mast3r?e.m_success:e.sp_success;
status=ok?'<span class="ok">&#10003; Success</span>':'<span class="fail">&#10007; Failed</span>';
}
var trialDisplay=e.trial.slice(-12);
d.innerHTML='<div class="trial">'+(trialDisplay!==lt?trialDisplay:'')+' '+tag+'</div><div class="qlabel">Q'+e.seq+'</div><div class="status">'+status+'</div>';
lt=trialDisplay;d.onclick=(function(idx){return function(){sel(idx);};})(i);sb.appendChild(d);
});
rSteps();
}
function rSteps(){
var bar=document.getElementById('stepBar');bar.innerHTML='';
ST.forEach(function(s){
var b=document.createElement('button');
b.className='step-btn'+(cs===s.id?' active':'');
b.innerHTML=s.label;
b.onclick=(function(sid){return function(){cs=sid;rSteps();render();};})(s.id);bar.appendChild(b);
});
}
function sel(i){
ci=i;
document.querySelectorAll('.sidebar-item').forEach(function(e){e.classList.remove('active');});
var el=document.querySelector('.sidebar-item[data-idx="'+i+'"]');
if(el){el.classList.add('active');el.scrollIntoView({block:'nearest'});}
render();
}
function render(){
if(ci<0||ci>=filtered.length)return;
var e=filtered[ci],v=document.getElementById('viewArea'),st=e.steps||{},t=e.timings||{};
var tb=document.getElementById('timingBar');
var hc=e.has_comparison;
if(hc&&Object.keys(t).length>0){
tb.innerHTML=
'<span>SP: <span class="tv">'+(t.sp_match_ms||0).toFixed(0)+'ms</span></span>'+
'<span>MASt3R: <span class="tv">'+(t.m_match_ms||0).toFixed(0)+'ms</span></span>';
}else{tb.innerHTML='<span style="color:#64748b">Production query (no benchmark timing)</span>';}
if(cs==='s1'||!hc){
var ok=e.is_post_mast3r?e.m_success:e.sp_success;
var label=ok?'&#10003; Localization Successful':'&#10007; Localization Failed';
var color=ok?'#10b981':'#ef4444';
var pipeline=e.is_post_mast3r?'MASt3R pipeline':'SuperPoint pipeline';
v.innerHTML='<div class="panel"><div class="panel-hdr shared">Query Image</div>'+
'<div class="panel-img">'+(st.s1_query?'<img src="/img/'+st.s1_query+'">':'<div class="no-data">No image available</div>')+'</div>'+
'<div class="panel-foot" style="color:'+color+'">'+label+' | '+e.trial.slice(-12)+' Q'+e.seq+' | '+pipeline+'</div></div>';
return;
}
if(cs==='s2'&&hc){
v.innerHTML='<div class="panel"><div class="panel-hdr shared">SuperPoint Keypoints</div>'+
'<div class="panel-img">'+(st.s2_keypoints?'<img src="/img/'+st.s2_keypoints+'">':'')+'</div></div>';
}else if(cs==='s3'&&hc){
v.innerHTML='<div class="panel"><div class="panel-hdr shared">VPR Candidates</div>'+
'<div class="panel-img">'+(st.s3_vpr?'<img src="/img/'+st.s3_vpr+'">':'')+'</div></div>';
}else if(cs==='s5'&&hc){
var spF=e.sp_success?e.sp_inliers+' inliers':'FAILED';
var mF=e.m_success?e.m_inliers+' inliers':'FAILED';
v.innerHTML=
'<div class="panel"><div class="panel-hdr sp">SuperPoint+LightGlue</div>'+
'<div class="panel-img">'+(st.s5_match_sp?'<img src="/img/'+st.s5_match_sp+'">':'')+'</div>'+
'<div class="panel-foot">'+spF+'</div></div>'+
'<div class="panel"><div class="panel-hdr pnp">MASt3R &#8594; PnP</div>'+
'<div class="panel-img">'+(st.s5_match_m3r?'<img src="/img/'+st.s5_match_m3r+'">':'')+'</div>'+
'<div class="panel-foot">'+mF+'</div></div>';
}else if(cs==='s6'&&hc){
v.innerHTML=
'<div class="panel"><div class="panel-hdr shared">Query</div>'+
'<div class="panel-img">'+(st.s1_query?'<img src="/img/'+st.s1_query+'">':'')+'</div></div>'+
'<div class="panel"><div class="panel-hdr shared">Floorplan (Red=SP Green=MASt3R)</div>'+
'<div class="panel-img">'+(st.s6_floorplan?'<img src="/img/'+st.s6_floorplan+'">':'')+'</div></div>';
}
}
document.addEventListener('keydown',function(ev){
if(ev.key==='ArrowDown'||ev.key==='j'){ev.preventDefault();if(ci<filtered.length-1)sel(ci+1);}
else if(ev.key==='ArrowUp'||ev.key==='k'){ev.preventDefault();if(ci>0)sel(ci-1);}
else if(ev.key>='1'&&ev.key<='5'){ev.preventDefault();cs=ST[parseInt(ev.key)-1].id;rSteps();render();}
});
init();
</script>
</body>
</html>"""
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        p=urllib.parse.urlparse(self.path).path
        if p in('/','index.html'):
            mf=os.path.join(COMP_DIR,'manifest.json')
            m=open(mf).read() if os.path.exists(mf) else '[]'
            self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers()
            self.wfile.write(HTML.replace('MANIFEST_JSON',m).encode())
        elif p.startswith('/img/'):
            fp=os.path.join(COMP_DIR,p[5:])
            if os.path.exists(fp):
                self.send_response(200);self.send_header('Content-Type','image/jpeg');self.end_headers()
                self.wfile.write(open(fp,'rb').read())
            else:self.send_response(404);self.end_headers()
        else:self.send_response(404);self.end_headers()
    def log_message(self,*a):pass
if __name__=='__main__':
    print(f'http://0.0.0.0:{PORT}');print('Keys: up/down=nav, 1-5=steps')
    http.server.HTTPServer(('0.0.0.0',PORT),H).serve_forever()
