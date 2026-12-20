from pathlib import Path
import matplotlib as m
m.use('Agg')
import re,hashlib,numpy as np
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Patch
from matplotlib.colors import to_hex,to_rgb
from matplotlib.collections import PathCollection
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.transforms import Bbox
from matplotlib.ticker import MaxNLocator
T='Times New Roman'
SETTINGS={'pdf.fonttype':42,'font.family':T,'mathtext.fontset':'custom','mathtext.rm':T,'mathtext.it':T+':italic','mathtext.bf':T+':bold','mathtext.sf':T,'mathtext.cal':T,'mathtext.default':'it','svg.fonttype':'path','svg.hashsalt':'FRP-CFST','axes.unicode_minus':True}

ink='#1B3244';grid='#D7E2E9';blue='#0072B2';orange='#D55E00';slate='#64748B';teal='#008C83';purp='#7A638E'
MC=[blue,orange,slate,teal];MK=['o','s','^','D'];ML=['Raw GPR','Membrane GPR','Raw KRR','Membrane KRR']
SC=[orange,blue,teal,'#A54D88','#57439A','#1199C2'];SL=['Che','Ding','Lu','Mohammed','Tao','Wei']
SW=[0,2,3,4,5];SS=['o','s','^','D','v','P']
D=['#147D72','#ACD4C4','#BF562E','#CBD4DC'];DL=['Minimum sufficient','Sufficient, excess','Insufficient','Rejected']
WC=[blue,teal,orange];WL=['37 differences','26 groups','5 sources']
def hashdata(A):
 h=hashlib.sha256()
 def put(v):
  try:h.update(np.asarray(v,dtype='<f8').tobytes())
  except:h.update(str(v).encode())
 for a in A:
  for l in a.lines:put(l.get_xdata());put(l.get_ydata())
  for l in a.collections:
   put(l.get_offsets())
   if hasattr(l,'get_segments'):
    for seg in l.get_segments():put(seg)
   if l.get_array() is not None:put(l.get_array())
   if hasattr(l,'get_coordinates'):put(l.get_coordinates())
  for b in a.patches:
   if hasattr(b,'get_width'):put([b.get_x(),b.get_y(),b.get_width(),b.get_height()])
   else:put(b.get_path().vertices)
 return h.hexdigest()
def dot(c,k='o',line='',op=False,size=4.7):
 return Line2D([],[],color=c,marker=k,ms=size,markerfacecolor='white' if op else c,markeredgecolor=c,mew=.85,ls=line or 'None',lw=1.3)
def bar(c):return Patch(fc=c,ec='none')
def key(C,L):return list(zip([bar(c) for c in C],L))
def models(ln=False,ct=4):return [(dot(MC[j],MK[j],('-' if j<2 else '--') if ln else ''),ML[j]) for j in range(ct)]
def src(s=SW,sh=True):return [(dot(SC[j],SS[j] if sh else 'o'),SL[j]) for j in s]
def scatter(c,col,k=None,op=False,size=None):
 if k:
  z=MarkerStyle(k);c.set_paths([z.get_path().transformed(z.get_transform())])
 c.set_facecolor('white' if op else col);c.set_edgecolor(col if op else 'white');c.set_linewidth(.95 if op else .35);c.set_alpha(1)
 if size:c.set_sizes([size])
def line(l,c,k=None,ls=None,op=False,sz=4.5):
 l.set_color(c);l.set_markeredgecolor(c);l.set_markerfacecolor('white' if op else c)
 if k:l.set_marker(k);l.set_markersize(sz);l.set_markeredgewidth(.85 if op else .5)
 if ls:l.set_linestyle(ls)
def recolor(a,d):
 def new(c):
  try:return d.get(to_hex(c).lower())
  except:return None
 for l in a.lines:
  if c:=new(l.get_color()):line(l,c)
 for p in a.patches:
  if c:=new(p.get_facecolor()):p.set_facecolor(c)
  if c:=new(p.get_edgecolor()):p.set_edgecolor(c)
 for l in a.collections:
  for which in ['edgecolor','facecolor']:
   arr=getattr(l,'get_'+which)()
   if len(arr) and any(new(c) for c in arr):getattr(l,'set_'+which)([new(x) or x for x in arr])
def plain(s):
 if s=='Pi7 N':return r'$\Pi_7$ N'
 s=s.replace('Mem6 GPR','Membrane GPR').replace('GPR Mem6 N','Membrane GPR').replace('Mem6','Mem.').replace('Omitted source, values are source MAPE (%)','Held-out source MAPE (%)').replace('Increment MAE (kN), source pair counts in brackets','Gain MAE (kN)').replace('adequate','sufficient').replace('Adequate','Sufficient').replace('percentage points','pp').replace('Deng / Li','Deng/Li').replace('DengLi','Deng/Li').replace('Membrane minus Raw','Membrane minus raw')
 for g in ['GPR','KRR']:
  for s1,s2 in [('Raw','Raw'),('raw','Raw'),('membrane','Membrane'),('Mem.','Mem.'),('mem.','Mem.')]:
   s=s.replace(g+' '+s1,s2+' '+g).replace(g+'\n'+s1,s2+'\n'+g)
 return s.replace(r'\beta_{\Delta}=1',r'\beta_{\mathrm{\Delta}}=\mathrm{1}').replace(r'\beta_{\Delta}',r'\beta_{\mathrm{\Delta}}').replace(r'e_{\Delta}',r'e_{\mathrm{\Delta}}').replace('P90 of specimen-mean APE (%)','P90 of mean APE (%)').replace('Change from random-inner MAPE (pp)','MAPE change (pp)').replace('Records in each outer partition','Records per partition').replace('Mean best inner OOF MAPE (%)','Mean best MAPE (%)').replace('Best-at-8 minus best-at-32 (pp)','MAPE at 8 − 32 trials (pp)').replace('Maximum absolute elasticity difference','Max. elasticity\ndifference (absolute)').replace('Cumulative resampling fraction','Cumulative fraction').replace('Mean signed capacity error (kN)','Mean signed error (kN)').replace('Model concrete strength (MPa)','Concrete strength (MPa)').replace('Mean paired error contrast (kN)','Paired error (kN)').replace('− descriptor-only','− descriptor only').replace('Log reference ratio, ','Log ratio, ').replace('Layer-gain','Gain').replace('Increment MAE','Gain MAE').replace('Tested thickness increment','Thickness increment').replace('Mean absolute error (kN)','MAE (kN)').replace('Mean peak capacity','Mean capacity').replace('Membrane GPR APE','Membrane GPR APE')
def textstyle(t,sz=None):
 t.set_fontname(T);t.set_math_fontfamily('custom')
 if sz:t.set_fontsize(sz)
 if to_hex(t.get_color()) in ('#000000','#19364b','#27323a','#25313a'):t.set_color(ink)
def labels(A):
 for a in A:
  for axis in (a.xaxis,a.yaxis):
   ts=axis.get_ticklabels();ns=[plain(t.get_text()) for t in ts]
   if any(t.get_text()!=s for t,s in zip(ts,ns)):
    axis.set_ticks(axis.get_ticklocs(),labels=ns)
   for t in axis.get_ticklabels():textstyle(t,8.6)
   t=axis.label;t.set_text(plain(t.get_text()));textstyle(t,9.35);t.set_color(ink);axis.labelpad=3
   textstyle(axis.offsetText,8.3)
  a.tick_params(axis='both',which='major',labelsize=8.6,pad=3,length=2.6,width=.64,colors=ink)
  for s in a.spines.values():s.set_color('#405668');s.set_linewidth(.65)
  for l in a.get_xgridlines()+a.get_ygridlines():l.set_color(grid);l.set_linewidth(.5);l.set_alpha(1);l.set_linestyle('-')
  for l in a.lines:
   l.set_linewidth(1.3 if l.get_linewidth()>=1.1 else .85)
   if l.get_linestyle()=='None':l.set_linewidth(.88)
  for c in a.collections:
   c.set_rasterized(False)
   if c.get_alpha() is not None:c.set_alpha(1)
  for t in list(a.texts):
   if re.fullmatch(r'\([a-z]\)',t.get_text().strip()):t.remove();continue
   textstyle(t,8.3)
   if 'beta_' in t.get_text():t.set_text(plain(t.get_text()))
  a.set_title('')
def clean(a,*terms):
 for t in list(a.texts):
  if any(s in t.get_text() for s in terms):t.remove()
def arrange(f,A,n,N):
 W=540.;G=10.;C=3 if n in ['6','S9','S10','S16'] else 2
 R=(N+C-1)//C
 H={'4':500,'5':477,'6':355,'7':463,'8':486,'9':592,'10':508,'11':366,'S4':473,'S9':567,'S10':567,'S11':467,'S12':331,'S13':477,'S14':477,'S15':491,'S16':337,'S17':391,'S18':530,'S19':503}[n]
 cw=(W-8-(C-1)*G)/C
 f.set_size_inches(W/72,H/72);f.set_dpi(144);f.set_facecolor('white')
 for t in list(f.texts):t.remove()
 old={}
 for i,a in enumerate(A):
  l=a.get_legend()
  if l:old[i]=list(zip(l.legend_handles,[plain(t.get_text()) for t in l.texts]));l.remove()
 for l in list(f.legends):l.remove()
 labels(A);local={j:(l,2) for j,l in old.items()};globalkeys=[];ann={}
 def loc(j,k,nc=2):local[j]=(k,nc)
 def comm(k,nc):globalkeys.append((k,nc))
 def ren(j,L,nc=2):loc(j,[(h,a) for (h,b),a in zip(old[j],L)],nc)
 for j,a in enumerate(A[:N]):
  if n in ['8','10','S15','S16','S18','S19'] and not(n=='8' and j in [0,1] or n=='S19' and j==3):recolor(a,dict(zip(['#24669b','#c86636','#6d7890','#3e917d'],MC)))
  if n in ('4','5','7','S4','S11','S14') and not (n in ('7','S11','S14') and j in [0,1,2,3,4,5] and ((n=='7' and j not in [4,5]) or (n=='S11' and j==2) or (n=='S14' and j!=3))):recolor(a,{'#009e9e':teal})
  if n in ('10','11','S17','S18','S19') and not(n=='11' and j>=2):
   recolor(a,{'#167d71':D[0],'#b9d9cc':D[1],'#ce714e':D[2],'#ccd1d6':D[3],'#278f85':D[0],'#ce6a35':D[2],'#3a927e':D[0],'#cf7553':D[2],'#cbd2d8':D[3],'#3e917d':D[0],'#a9cec0':D[1],'#c86636':D[2],'#d6dde3':D[3]})
  if (n=='7' and j in [0,2,3]) or (n=='S11' and j==2) or (n=='S14' and j in [0,1,4]) or (n=='4' and j==3):
   ii=range(6) if n=='4' else SW
   for h,ii0 in zip(a.collections,ii):scatter(h,SC[ii0],SS[ii0],size=23)
   loc(j,src(ii),3)
 if n=='4':
  ren(0,['Test ratio','Training mean','Reconstruction'])
  ren(1,['Total','Fixed kernel','Kernel refit'],3)
  loc(2,[(dot(teal),'N reference'),(dot(orange,'s'),'M with N kernel'),(dot('#657885','^'),'M after refit')],2)
  loc(4,key(WC,WL),3)
  loc(5,[(dot(teal),'N-fitted kernel'),(dot(orange,'s'),'M-fitted kernel')])
 if n in ['5','S4']:
  for j in ([0,1] if n=='5' else [0,1,2,4]):
   for k,l in enumerate(A[j].lines[:4]):
    line(l,MC[k],MK[k],'-' if k<2 else '--',sz=4 if n=='5' else 3.3)
    if n=='S4':l.set_markevery([0,7,15,23,31] if len(l.get_xdata())>=32 else 4)
  comm(models(True),4)
  if n=='5':
   clean(A[4],'Test appearances')
   loc(5,key(WC,WL),3)
   ren(3,['Specimen holdout','Source holdout'])
  else:
   for j,c in enumerate(A[3].collections):scatter(c,MC[j],MK[j],size=12)
   ren(5,['Candidate warning','Selected warning']);clean(A[5],'0 failed candidates')
 if n=='6':
  for j in range(1,5):
   for k,l in enumerate(A[j].lines):
    u=k%5;line(l,([ink]+MC)[u],(['D']+MK)[u],sz=4.2)
  comm([(dot(ink,'D'),'Published formula')]+models(),5)
  clean(A[0],'Formula development');clean(A[5],'Negative values')
  loc(0,[(dot('#556477',size=3),'Formula source')],1)
  for j in [0,5]:
   for t in A[j].texts:textstyle(t,7.8)
 if n=='7':
  clean(A[0],'positive gains');clean(A[2],'Delta J')
  recolor(A[5],{teal.lower():orange,'#009e9e':orange})
  loc(5,key(MC[:2],ML[:2]))
  loc(4,key(WC,['Specimens','Groups','Gains']),3)
 if n=='8':
  recolor(A[0],dict(zip(['#24669b','#c86636','#3e917d'],[blue,orange,teal])))
  loc(0,key([blue,orange,teal],['CFRP','GFRP','BFRP']),3);loc(1,old[1],3)
  for j in [2,3,4]:
   for k,c in enumerate(A[j].collections):scatter(c,MC[k],MK[k],size=28 if j<4 else 48)
   loc(j,models(ct=2 if j<4 else 4))
  for t in A[4].texts:textstyle(t,8.1)
  A[4].set_ylim(58,159)
  for b in A[5].patches[4:]:b.set_facecolor(blue)
  loc(5,key(['#CBD1D8',blue],['Original training','Expanded training']))
 if n=='10':
  for j in [1,2]:loc(j,key(D,DL))
  ren(0,['Measured','Descriptors','Conditioned',r'Demand $1.50N_{\mathrm{nom}}$'])
  ren(3,['Insufficient to sufficient','Rejected to sufficient','Sufficient to insufficient','Sufficient to rejected','Net change'])
  loc(4,[(dot(D[0]),'Sufficient'),(dot(D[2],'s'),'Insufficient')])
  for j in range(4):
   for k in [0,1]:scatter(A[5].collections[j*2+k],MC[j],MK[j],k==0,36)
  clean(A[5],'Open:');loc(5,models()+[(dot(ink,op=True),'Descriptors'),(dot(ink),'Conditioned')],3)
 if n=='11':
  loc(0,key([D[0],D[2],D[3]],['Sufficient','Insufficient','Rejected']),3)
  recolor(A[0],{'#b5bec6':D[3]});clean(A[1],'Same supplied','Points and');loc(1,[(dot(D[0]),'Sufficient'),(dot(D[2],'s'),'Insufficient')])
  for i in (3,9):line(A[1].lines[i],D[2],'s')
  for j in [2,3]:
   for k,l in enumerate(A[j].lines[:4]):line(l,MC[k//2])
   if j==3:
    for l in A[j].lines[4:]:line(l,purp)
   loc(j,[(dot(blue,'None','-'),'Raw GPR'),(dot(orange,'None','-'),'Membrane GPR'),(dot(ink,'None','-'),'Additive'),(dot(ink,'None','--'),'Proportional')]+([(dot(purp,'None',':'),'Mechanical')] if j==3 else []),3)
  clean(A[3],'Exact threshold')
 if n in ['S9','S10']:
  for j in range(N):
   a=A[j]
   for k,q in enumerate([None,1,0]):
    line(a.lines[k],ink if k==0 else MC[q],'o' if k==0 else MK[q],['-','--',':'][k],k>0,4.5)
   ann[j]=a.texts[0].get_text();a.texts[0].remove()
  for a in A[N:]:a.remove()
  comm([(dot(ink,'o','-'),'Measured'),(dot(blue,'o',':',True),'Raw GPR'),(dot(orange,'s','--',True),'Membrane GPR')],3)
 if n=='S11':
  for j,c in enumerate(A[0].collections):scatter(c,MC[j],MK[j],size=30)
  loc(0,models(ct=2))
  for j in [1,3,4,5]:loc(j,[(dot(c,k),l) for c,k,l in zip(WC,['o','s','^'],['Difference','Group','Source'])],3)
  clean(A[2],'All 26');clean(A[5],'3,125')
 if n=='S12':
  for a in A:recolor(a,{'#009e9e':orange})
  loc(0,key(MC[:2],ML[:2]))
  for j in [1,2,3]:
   for k,l in enumerate(A[j].lines[:2]):
    line(l,MC[k],MK[k],'-' if k==0 else '--',sz=3.7);l.set_markevery(max(1,len(l.get_xdata())//10))
   loc(j,[(dot(blue,'o','-'),'Raw GPR'),(dot(orange,'s','--'),'Membrane GPR')]+(old[3] if j==3 else []),3)
 if n=='S13':
  comm(src(range(6),False),6)
  comm([(dot(ink,k),t) for k,t in zip(['o','s','^'],['CFRP','GFRP','BFRP'])],3)
  for a in A:recolor(a,dict(zip(['#d55e00','#1d5f9c','#009e73','#9a60a5','#6a4195','#008cb8'],SC)))
 if n=='S14':
  recolor(A[2],dict(zip(['#d55e00','#009e73','#9a60a5','#6a4195','#008cb8'],[SC[j] for j in SW])))
  loc(2,key([SC[j] for j in SW],[SL[j] for j in SW]),3)
  loc(3,key(WC,WL),3)
  for j,k in enumerate(SW):
   for v in (0,1):scatter(A[5].collections[j*2+v],SC[k],['o','D'][v],v==0,22 if not v else 32)
  clean(A[2],'Below zero');clean(A[5],'Open:');loc(5,[(dot(ink,op=True),'26 groups'),(dot(ink,'D'),'5 sources')])
 if n in ['S15','S16']:
  for j in ([1,4] if n=='S15' else range(6)):
   for k,l in enumerate(A[j].lines[0 if j==4 and n=='S15' else 3:][:4]):line(l,MC[k],MK[k],'-' if k<2 else '--')
  comm(models(True),4)
  if n=='S15':
   loc(0,old.get(0,[(dot('#C8CDD4'),'Original 79'),(dot('#142f4d','s'),'Ostrowski'),(dot('#b86132','D'),'Li/Liu')]),3)
   loc(1,[(dot('#8A949E'),'Tests'),(dot(ink,'_'),'Mean ± SD')]);loc(2,[(dot(ink,'_',size=8),'Measured gain')],1)
   clean(A[5],'Measured:');loc(5,[(dot(ink,'None','--'),'Measured capacity (2360 kN)')],1)
  else:comm([(dot('#8A949E'),'Individual tests'),(dot(ink,'_',size=8),'Mean ± SD for replicates')],2)
 if n=='S17':
  A[1].set_xticks(A[1].get_xticks(),labels=['Raw\nGPR','Mem.\nGPR','Raw\nKRR','Mem.\nKRR']*2)
  A[1].tick_params(axis='x',labelsize=7.6)
  loc(0,key([D[1],'#33658A',D[3]],['First level sufficient','Feasible above first','No sufficient level']),2)
  loc(2,key(D,DL))
  for t in list(A[0].texts):
   if t.get_text().isdigit() and int(t.get_text())<28:t.remove()
 if n=='S18':
  for t in A[0].texts:t.set_fontsize(7.55);t.set_va('center');t.set_y(t.get_position()[1]+.05)
  loc(0,key([D[0],D[2],D[3]],['Sufficient','Insufficient','Rejected']),3)
  for j in range(4):line(A[1].lines[j*3],MC[j],MK[j])
  loc(2,[(dot(D[0]),'Sufficient'),(dot(D[2],'s'),'Insufficient')])
  clean(A[3],'training sources');clean(A[5],'○ A')
  loc(4,[(dot(D[0]),'Sufficient'),(dot(D[2]),'Insufficient'),(dot(ink,op=True),'Additive'),(dot(ink),'Proportional')])
  loc(5,[(bar(c),l) for c,l in zip(MC,ML)]+[(dot(ink,op=True),'Additive'),(dot(ink,'^'),'Proportional'),(dot(ink,'D'),'Mechanical')],3)
 if n=='S19':
  comm([(A[0].lines[i],s) for i,s in enumerate(['Raw GPR, additive','Raw GPR, proportional','Membrane GPR, additive','Membrane GPR, proportional','Mechanical, fitted','Mechanical, unfitted'])],3)
  loc(3,key(D,DL));clean(A[2],'varepsilon');clean(A[5],'Additive:')
  loc(4,[(dot(ink),'Deng/Li (4)'),(dot(ink,'s',op=True),'Ostrowski (3)')])
  loc(5,[(dot(slate),'Candidates'),(dot(ink,'_',size=9),'Median'),(dot(ink,'None','--'),'Additive')],3)


 if n=='S4':
  for a in A[:3]:
   a.set_xlim(.15,32.85)
  A[3].set_ylabel('Improvement (pp)')
 if n=='S12':
  A[1].lines[0].set_markevery(1);A[1].lines[1].set_markevery(1)
  A[2].set_ylabel('Max. absolute\n elasticity difference')
 if n=='S15':A[0].set_ylabel('Concrete strength\ncoordinate (MPa)')
 if n=='4':A[0].set_ylabel(r'Log ratio $r$')
 if n=='S11':A[5].set_ylabel('Cumulative fraction')
 if n=='S14':A[5].set_ylabel('Mean paired\nerror contrast (kN)')
 if n=='5':
  A[1].set_ylabel('P90 of mean APE (%)');A[3].set_ylabel('MAPE change (pp)');A[4].set_ylabel('Records per fold')
  for j in [0,1,4,5]:
   lo,hi=A[j].get_ylim();A[j].set_ylim(lo,hi*.93)
 if n=='S13':
  for a in A[:5]:
   for c in a.collections:
    if len(c.get_offsets()):c.set_sizes([21])
 if n=='S19':
  A[5].set_ylabel(r'Sensitivity $\kappa_j$')
 if n=='S17':
  a=A[0];clean(a,*'0123456789')
  for b in range(9):
   v=[round(a.patches[9*j+b].get_width()) for j in range(3)]
   a.text(sum(v)+5,b,' / '.join(map(str,v)),ha='left',va='center',fontsize=7.9,color=ink)
  a.set_xlim(0,595);a.set_xticks([0,100,200,300,400,500])
  loc(0,key([D[1],'#33658A',D[3]],['First level sufficient','Feasible above first','No sufficient level']),2)
 if n=='4':
  for j,c in enumerate(A[2].collections):
   scatter(c,[teal,orange,slate][j],['o','s','^'][j],j==1,[18,28,12][j])
  loc(2,[(dot(teal),'N reference'),(dot(orange,'s',op=True),'M with N kernel'),(dot(slate,'^'),'M after refit')],2)
  for t in A[3].collections:t.set_sizes([16])
  A[4].set_xticks(A[4].get_xticks(),labels=[r'Raw $N$',r'$\Pi_7$ $N$',r'Mem. $N$',r'Mem. $M$'])
  for t in A[4].get_xticklabels():t.set_rotation(0)
 if n=='S14':
  A[5].set_xticks(A[5].get_xticks(),labels=[SL[i] for i in SW]);A[5].tick_params(axis='x',labelrotation=0,labelsize=8.2)
  for t in A[5].get_xticklabels():t.set_rotation(0);t.set_ha('center')
 if n=='5':A[2].set_xticks(A[2].get_xticks(),labels=SL);A[2].tick_params(axis='x',labelsize=7.8)
 if n=='8':
  for a in A[2:4]:
   for j,c in enumerate(a.collections):
    if j==0:scatter(c,MC[j],MK[j],True,34)
    else:scatter(c,MC[j],MK[j],False,16)
  for j in [2,3]:loc(j,[(dot(blue,'o',op=True),'Raw GPR'),(dot(orange,'s'),'Membrane GPR')])
 if n=='S11':
  scatter(A[0].collections[0],blue,'o',True,38);scatter(A[0].collections[1],orange,'s',False,17)
  loc(0,[(dot(blue,'o',op=True),'Raw GPR'),(dot(orange,'s'),'Membrane GPR')])
 canvas=FigureCanvasAgg(f);ren=canvas.get_renderer();s=72/f.dpi
 def leg(key0,nc,x,y,limit,glob=False):
  if not key0:return 0
  nc=min(nc,len(key0));fsize=8.65
  while True:
   k=f.legend([v[0] for v in key0],[v[1] for v in key0],ncol=nc,frameon=False,fontsize=fsize,handlelength=1.62 if glob or nc<3 else 1.16,handletextpad=.38,labelcolor=ink,columnspacing=.98 if glob else .78,labelspacing=.32,borderpad=0,borderaxespad=0,loc='upper center',bbox_to_anchor=(x/W,1-y/H),bbox_transform=f.transFigure)
   box=k.get_window_extent(ren)
   if box.width*s<=limit or nc==1 and fsize<7.4:break
   k.remove()
   if fsize>8:fsize-=.35
   else:nc-=1;fsize=8.6
  return box.height*s
 top=3.5
 for ke,nc in globalkeys:top+=leg(ke,nc,W/2,top,W-12,True)+5
 gh=[13.5]*R
 for j,(keys,nc) in local.items():
  x0=4+(j%C)*(cw+G)
  gh[j//C]=max(gh[j//C],leg(keys,nc,x0+cw/2+9,0,cw-24)+5)
  f.legends[-1].remove()
 gap=10.;bt=4
 btm=[33.]*R
 if n=='6':btm=[36,36]
 if n=='9':btm=[28,28];gh=[32,32]
 if n in ['S9','S10']:btm=[30]*5
 if n=='S17':btm=[47,32]
 if n in ['5','7','8','S4','S15','S19']:btm[2]=39
 room=H-top-(R-1)*gap-bt-sum(gh)-sum(btm)
 ht=[room/R]*R
 if n=='9':ht=[room*.785,room*.215]
 if n=='6':ht=[room*.55,room*.45]
 if n=='S18':ht=[room*.38,room*.31,room*.31]
 y=top;boxes=[]
 for ir in range(R):
  for col in range(C):
   i=ir*C+col
   if i>=N:continue
   x=4+col*(cw+G)
   f.text(x/W,1-(y-.5)/H,'('+chr(97+i)+')',ha='left',va='top',color=ink,size=12.1,weight='bold',fontname=T)
   if i in local:leg(*local[i],x+cw/2+9,y+1,cw-24)
   if i in ann:f.text((x+cw/2+9)/W,1-(y+1)/H,ann[i],ha='center',va='top',color=ink,fontsize=8.65)
   boxes.append((x,H-(y+gh[ir]+ht[ir]),cw,ht[ir]))
  y+=gh[ir]+ht[ir]+btm[ir]+gap
 if n in ('S9','S10'):
  xx=4+cw+G+75;yy=boxes[-1][1]+ht[-1]*.65
  for i,(num,t) in enumerate([(13,'Control groups'),(34 if n=='S9' else 29,'Specimens'),(21 if n=='S9' else 16,'Thickness gains')]):
   f.text((xx+101*i)/W,yy/H,str(num),ha='center',va='center',weight='bold',fontsize=16,color=ink)
   f.text((xx+101*i)/W,(yy-17)/H,t,ha='center',va='center',fontsize=9,color=ink)
 for i,(x,y,w,h) in enumerate(boxes):
  a=A[i];a.set_aspect('auto');a.set_axes_locator(None);a.set_position([(x+45)/W,y/H,(w-58)/W,h/H])
  if n=='9' or n=='S17' and i==1:
   z=A[i+4 if n=='9' else 4];z.set_axes_locator(None);z.set_box_aspect(None);z.set_position([(x+31)/W,(y+h+6)/H,(w-48)/W,5] if n=='9' else [(x+w-14)/W,y/H,5/W,h/H])
 canvas.draw()
 for i,(x,y,w,h) in enumerate(boxes):
  a=A[i];ex=a.get_window_extent(ren);tb=a.get_tightbbox(ren)
  left=max(4,(ex.x0-tb.x0)*s+1.8);right=max(5,(tb.x1-ex.x1)*s+1.8)
  low=max(0,(ex.y0-tb.y0)*s-btm[i//C]+1.2);high=max(0,min(5,(tb.y1-ex.y1)*s))
  if n in ['S9','S10','S16']:left=(45 if i%C==0 or n=='S16' else 29);right=11
  if n=='6':left=49;right=4;high=2
  if n=='9':
   left=54;right=9;high=9
   z=a.collections[0].colorbar.ax;z.set_position([(x+left)/W,(y+h-2)/H,(w-left-right)/W,5/H])
  if n=='S17' and i==1:
   right=46;A[4].set_position([(x+w-40)/W,(y+low)/H,5/W,(h-high-low)/H])
  a.set_position([(x+left)/W,(y+low)/H,(w-left-right)/W,(h-high-low)/H])
  if w-left-right<80 or h-low-high<40:raise ValueError('Insufficient room for panel '+chr(97+i))
 canvas.draw()
 return f

FIGURES = {'Classical_Benchmarks': '6', 'Expanded_experimental_assessment': '8', 'Source_composition_effects': '9', 'Engineering_decision_mechanism': '10', 'Information_and_stability': '11', 'Frozen_external_validation': 'S15', 'Additional_control_groups': 'S16', 'Engineering_decision_diagnostics': 'S17', 'Information_matched_policies': 'S18', 'Anchor_error_propagation': 'S19'}
CAPTIONS = {'6': 'Published formulas and four source-held-out models on matched subsets. (a) Eligible specimens by source. Dots mark formula development or evaluation sources. (b), (c) Capacity MAPE by specimen and source. (d), (e) Gain MAE by pair and source. (f) Raw GPR minus formula gain MAE. Dashes mark empty subsets. Ding, Hassanein and Tao cover 54, 103 and 41 tests and 14, 44 and 24 gains, respectively.', '8': 'Source holdouts after database expansion. (a) Fibre and source counts, with added sources below the line. (b) Concrete strength versus diameter-to-wall-thickness ratio. (c), (d) GPR capacity MAPE and gain MAE by source. (e) Source-equal errors for 11 capacity and nine gain sources. Labels count correct signs among 48 gains. (f) Capacity MAPE on identical holdouts with and without 36 additional training specimens.', '9': 'Adding sources while holding out the same original tests. (a), (b) Reductions in capacity MAPE (percentage points) and gain MAE (kN) for 79 tests and 37 pairs. Digits indicate inclusion (1) of Deng/Li, Hu, Ostrowski, Xiong and Zeng in order. (c), (d) Marginal reductions averaged over 120 orders. Negative values indicate greater error.', '10': 'Selection among tested jackets. (a) Raw GPR for Ostrowski at 1.50 times nominal capacity. (b), (c) Outcomes before and after additive calibration. (d) Transitions and net changes (diamonds). (e) Changes with paired 95% intervals from 50,000 source and group resamples. (f) Demand met and excess thickness above the minimum among sufficient choices. Panels (b)–(f) weight nine sources equally for 215 attainable grid demands above the first mean.', '11': 'Ten rules with a common measured baseline. (a) Plus and multiplication signs indicate additive and proportional calibration. Gain coefficients are fitted or fixed at one. (b) Additive GPR minus the fitted mechanical rule, with 95% intervals from 50,000 paired resamples. (c) Insufficient choices versus relative baseline error. (d) Decisions unchanged across each symmetric error interval. All panels weight nine sources equally for 215 attainable grid demands.', 'S15': 'Predictions from four models frozen after fitting to 79 tests. (a) Concrete strength and length-to-diameter ratio for the development cohort, nine Ostrowski tests and one related-programme column. (b) Ostrowski capacities derived from reported peak stresses and gross area at three jacket thicknesses. Grey points are offset horizontally to distinguish individual tests. Black markers and bars show means and one sample standard deviation for three tests per level. (c) Measured and predicted gains between adjacent levels, sharing the middle level. (d) MAEs for nine capacities and two gains. (e) Mean predicted minus measured capacity by thickness. (f) Li/Liu column predictions using the converted cube strength, with measured capacity dashed.', 'S16': 'Source-held-out capacity predictions for six additional groups with 11 adjacent thickness gains. (a) Deng/Li carbon-fibre jackets. (b)–(d) Hu glass-fibre jackets with steel walls of 1, 1.5 and 2 mm, respectively. (e) Ostrowski carbon-fibre jackets. (f) Xiong carbon-fibre jackets with a 2 mm steel wall. Grey points show individual tests. Black markers show thickness-level means and bars span one sample standard deviation on either side where tests were repeated. Each line joins predictions from one model fitted without the evaluated source.', 'S17': 'Demand coverage and sensitivity of jacket selection in 32 groups from nine sources. (a) Counts by source in bar order. Demands are met at the first level, met only at a higher level or unmet. (b) Insufficient selections (%) with and without the measured first-level mean for 215 attainable demands above that mean. (c) Conditioned decisions for 199 attainable requests exceeding the mean by 0.05 to 1.00 times nominal capacity. The smallest and largest jackets are geometry-only rules. (d) Change in sufficient selections when the demand step falls from 0.05 to 0.025 times nominal capacity over the range 0.50 to 3.00, giving 426 eligible requests. Panels (c), (d) weight sources equally after averaging within groups and sources.', 'S18': 'Jacket selection with the same measured first-level mean. (a) Outcomes for ten rules. (b) Proportional (P) minus additive (A) differences in sufficient selections. (c) Additive GPR minus fitted mechanical differences in sufficient and insufficient selections. (d) Mechanical gain coefficients fitted to eight sources per omission. (e) Sufficient and insufficient selections for the Ding, Hassanein and Tao formulas on 82, 201 and 98 eligible demands in 11, 28 and 15 groups, respectively. (f) Insufficient versus sufficient selections for both alignments and two mechanical rules. Panels (a)–(d) and (f) concern 215 attainable demands above first-level capacity in 32 groups from nine sources. Rates weight sources equally. Bars show paired 95% percentile intervals from 50,000 source-then-group resamples retaining complete demand vectors.', 'S19': 'Effect of relative error in the supplied first-level mean capacity at fixed demands, measured capacities and candidate thicknesses. (a), (b) Sufficient selections and rejections. (c) Selections remaining sufficient throughout a symmetric error interval. Panels (a)–(c) show four GPR and two mechanical rules for 215 attainable demands above first-level capacity in 32 groups, weighting nine sources equally. (d) Exact outcome intervals for nine Ostrowski demands with additive membrane GPR. Dotted lines mark individual deviations from the first-level mean. (e) Ranges and means of sufficient-selection rates after substituting each of four Deng/Li or three Ostrowski first-level observations. Plus and multiplication signs denote additive and proportional alignment. (f) Sensitivity under proportional alignment for 48 higher-thickness candidates per model. Bars mark medians and the dashed line marks unit additive sensitivity.'}
def apply_style(fig,name,output):
    n=FIGURES[name]
    m.rcdefaults()
    m.rcParams.update(SETTINGS)
    axes=fig.axes
    count=4 if n in ('9','11','S17') else 6
    before=hashdata(axes[:count])
    arrange(fig,axes,n,count)
    if hashdata(axes[:count])!=before:
        raise ValueError("Layout altered the plotted data.")
    capfile='Figure_caption.txt' if n=='6' else name+'_caption.txt'
    (Path(output)/capfile).write_text(CAPTIONS[n]+'\n',encoding='utf8')
