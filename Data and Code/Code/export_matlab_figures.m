function export_matlab_figures(sourceFolder,outputFolder,redraw,include)
if nargin<3,redraw=false;end
if nargin<4,include=string.empty;end
files=dir(fullfile(sourceFolder,'**','*.fig'));
for k=1:numel(files)
    source=fullfile(files(k).folder,files(k).name);
    [~,stem]=fileparts(files(k).name);
    id=extractBefore(stem,'_');
    if ~isempty(include)&&~any(string(id)==include),continue,end
    [~,section]=fileparts(files(k).folder);
    destination=fullfile(outputFolder,section);
    if ~isfolder(destination),mkdir(destination);end
    out=fullfile(destination,stem);
    f=openfig(source,'invisible');D=f.UserData;
    if redraw
        close(f);assert(isstruct(D)&&strcmp(D.id,id),'Incorrect figure data.');
        f=makeFigure(D);
    end
    cleanup=onCleanup(@()close(f));
    set(f,'Color','white','Renderer','painters','PaperUnits','points');
    drawnow
    assert(isequaln(f.UserData,D),'Unexpected change in source data.');
    checked=findall(f,'-regexp','Tag','^Panel_[a-z]$');
    for j=1:numel(checked)
        panel=checked(j);
        assert(isempty(panel.Title.String),'Panel titles must be empty.');
        letter=findobj(panel,'Tag',['Letter_' panel.Tag(end)]);
        assert(isscalar(letter) && strcmp(letter.String,['(' panel.Tag(end) ')']));
        assert(strcmp(letter.FontName,'Times New Roman') && strcmp(letter.FontWeight,'bold'));
    end
    savefig(f,[out '.fig']);
    if ispc,print(f,[out '.emf'],'-dmeta','-painters');end
    print(f,[out '.svg'],'-dsvg','-painters');
    f.MenuBar='none';f.ToolBar='none';f.Units='points';
    f.Position=[10 10 f.PaperSize];drawnow
    canvas=axes(f,'Units','points','Position',[0 0 f.PaperSize],'Visible','off','XLim',[0 1],'YLim',[0 1]);
    patch('Parent',canvas,'XData',[0 1 1 0],'YData',[0 0 1 1],'FaceColor','white','EdgeColor','none');
    uistack(canvas,'bottom');
    exportgraphics(f,[out '.pdf'],'ContentType','vector','BackgroundColor','white');
    fprintf('%s, %d panels\n',stem,numel(checked))
    clear cleanup
end
end

function f=makeFigure(d)
switch d.id
 case 'Fig3',H=532;
 case 'FigS1',H=423;
 case 'FigS2',H=408;
 case 'FigS3',H=532;
 case 'FigS5',H=498;
 case 'FigS6',H=393;
 case 'FigS7',H=413;
 case 'FigS8',H=422;
end
W=540;
f=figure('Visible','off','Color','white','Units','points','Position',[12 20 W H],...
    'PaperUnits','points','PaperSize',[W H],'PaperPosition',[0 0 W H],...
    'PaperPositionMode','manual','Renderer','painters','UserData',d,...
    'DefaultAxesFontName','Times New Roman','DefaultTextFontName','Times New Roman',...
    'DefaultLegendFontName','Times New Roman','DefaultTextColor',[.095 .16 .23],...
    'DefaultTextFontSize',9.2,'DefaultAxesFontSize',9.3,'DefaultLegendFontSize',8.8);
p.blue=[0 114 178]/255;p.orange=[213 94 0]/255;p.grey=[100 116 139]/255;
p.green=[0 140 131]/255;p.dark=[29 46 65]/255;p.magenta=[165 77 136]/255;
p.ochre=[194 131 10]/255;p.sky=[60 147 198]/255;
p.model=[p.blue;p.orange;p.grey;p.green];
p.rep=[p.blue;p.ochre;p.green;p.magenta;p.sky;p.orange;p.dark];
p.names={'Raw {\itN}','Raw {\itM}','ζ_{9} {\itM}','Π_{7} {\itN}',...
    'Π_{7} {\itM}','Mem. {\itM}','Compact {\itM}'};
p.sources={'Che','Ding','Lu','Mohammed','Tao','Wei'};
p.family={'GPR','KRR'};p.infer={'Raw GPR','Membrane GPR','Raw KRR','Membrane KRR'};
switch d.id
 case 'Fig3',ablation(f,d,p);
 case 'FigS1',scope(f,d,p);
 case 'FigS2',sourceEffects(f,d,p);
 case 'FigS3',identities(f,d,p);
 case 'FigS5',reference(f,d,p);
 case 'FigS6',coverage(f,d,p);
 case 'FigS7',comparisons(f,d,p);
 case 'FigS8',gains(f,d,p);
end
end

function a=pane(f,index,pos)
a=axes(f,'Units','points','Position',pos,'PositionConstraint','innerposition',...
    'NextPlot','add','Box','off','TickDir','out','TickLength',[.012 .012],...
    'LineWidth',.65,'XColor',[.095 .16 .23],'YColor',[.095 .16 .23],...
    'Layer','bottom','YGrid','on','GridColor',[.835 .862 .891],'GridAlpha',1,...
    'MinorGridAlpha',1,'GridLineStyle','-','LabelFontSizeMultiplier',1.08,...
    'TickLabelInterpreter','tex','Tag',['Panel_' char(96+index)]);
text(a,0,0,['(' char(96+index) ')'],'Units','points','Position',...
    [4+270*mod(index-1,2)-pos(1),pos(4)+2,0],'FontSize',11.7,'FontWeight','bold',...
    'HorizontalAlignment','left','VerticalAlignment','bottom','Clipping','off',...
    'FontName','Times New Roman','Tag',['Letter_' char(96+index)]);
end

function L=key(a,h,names,ncols,offset,fs)
if nargin<5, offset=1;end
if nargin<6, fs=8.8;end
L=legend(a,h,names,'NumColumns',ncols,'Box','off','Interpreter','tex',...
    'TextColor',[.095 .16 .23],'FontSize',fs,'FontName','Times New Roman',...
    'Location','north','AutoUpdate','off');
L.ItemTokenSize=[12 8];L.Units='points';pp=L.Position;
col=270*(a.Position(1)>269);
xp=col+144-pp(3)/2; yp=sum(a.Position([2 4]))+offset;
id=[a.Parent.UserData.id '_' a.Tag(end)];
switch id
 case 'FigS1_d'
    xp=a.Position(1)+4; yp=sum(a.Position([2 4]))-pp(4)-3;
 case 'FigS2_d'
    xp=a.Position(1)+3; yp=sum(a.Position([2 4]))-pp(4)-3;
 case 'FigS3_e'
    xp=a.Position(1)+.53*a.Position(3)-pp(3)/2;
    yp=a.Position(2)+.535*a.Position(4)-pp(4)/2;
 case 'FigS6_d'
    xp=a.Position(1)+3; yp=sum(a.Position([2 4]))-pp(4)-2;
 case 'FigS8_a'
    xp=sum(a.Position([1 3]))-pp(3)-7; yp=a.Position(2)+8;
end
L.Position=[xp yp pp(3:4)];
if yp<sum(a.Position([2 4]))
    L.Box='on'; L.Color='white'; L.EdgeColor='none';
end
end

function h=columns(a,y,c,labels,angle)
h=bar(a,1:size(y,1),y,.87,'grouped','EdgeColor','none');
for k=1:numel(h),h(k).FaceColor=c(k,:);end
set(a,'XLim',[.45 size(y,1)+.55],'XTick',1:size(y,1),'XTickLabel',labels,...
    'XTickLabelRotation',angle);
end

function h=family(a,y,p)
h=columns(a,y,[p.blue;p.grey],p.names,31);
key(a,h,p.family,2);
end

function z=dots(a,xy,c,m,sz)
z=scatter(a,xy(:,1),xy(:,2),sz,c,'filled','Marker',m,'MarkerEdgeColor','white','LineWidth',.3);
end

function ref(a,x,y)
plot(a,x,y,'--','Color',[.20 .26 .31],'LineWidth',.85,'HandleVisibility','off');
end

function ablation(f,d,p)
for i=1:3
    pos=[39 394 220 117;311 394 220 117;39 216 220 117];
    lab={'Random-test MAPE, all (%)','Random-test MAPE, CFRP (%)','Source-weighted MAPE (%)'};
    a=pane(f,i,pos(i,:));family(a,d.bars{i},p);ylabel(a,lab{i});
    if i==3,ylim(a,[0 44]);else,ylim(a,[0 7]);yticks(a,0:2:6);end
end
a=pane(f,4,[366 216 165 117]);
h=barh(a,1:6,d.bars{4},.88,'grouped','EdgeColor','none');
h(1).FaceColor=p.blue;h(2).FaceColor=p.green;
set(a,'XGrid','on','YGrid','off','YDir','reverse','YTick',1:6,...
    'YTickLabel',strcat(p.names([1 2 3 4 5 6]),{' → '},p.names([2 3 5 5 6 7])),...
    'YLim',[.45 6.55],'XLim',[-.40 2.8],'XTick',0:.5:2.5);
xlabel(a,'Change in MAPE (percentage points)');
key(a,h,{'All fibres (79)','CFRP (68)'},2);
a=pane(f,5,[39 35 220 119]);
styles={'-o','-.d','--s',':^'};reps=[1 3 6 7];h=gobjects(1,4);
for j=1:4
 xy=d.curves{j};col=p.rep(reps(j),:);
 h(j)=plot(a,xy(:,1),xy(:,2),styles{j},'MarkerSize',4.5,'MarkerFaceColor','white',...
     'Color',col,'LineWidth',1.2);
end
set(a,'XTick',[8 16 24 32],'XLim',[6 34],'YLim',[4.75 6.95],'YTick',5:.5:6.5,'XGrid','on');
ylabel(a,'Best inner MAPE (%)');xlabel(a,'Completed tuning trials');
key(a,h,p.names(reps),4,1,8.8);
a=pane(f,6,[311 35 220 119]);
set(a,'XLim',[2.45 7.1],'YLim',[10 46],'XGrid','on');
xlabel(a,'Random-test MAPE (%)');ylabel(a,'Source-weighted MAPE (%)');
centres=[2.56 13;4.8 24;2.56 29;2.56 21;2.56 37;4.68 42;5.75 29];
for i=1:7
    x=d.bars{1}(i,:);y=d.bars{3}(i,:);c=p.rep(i,:);
    start=centres(i,:);start(1)=start(1)+.67*(i==1||i==3||i==4||i==5);
    if i==7,start=[6.35 31.5];end
    for u=1:2,plot(a,[start(1) x(u)],[start(2) y(u)],':','Color',c,'LineWidth',.65);end
    text(a,centres(i,1),centres(i,2),p.names{i},'FontSize',8.8,'Color',.82*c);
end
marks={'o','^'};
for u=1:2
   for i=1:7,dots(a,[d.bars{1}(i,u) d.bars{3}(i,u)],p.rep(i,:),marks{u},28);end
   h(u)=dots(a,[nan nan],p.dark,marks{u},28);
end
key(a,h(1:2),p.family,2);
end

function scope(f,d,p)
fib={'CFRP','GFRP','BFRP'};sh={'o','s','^'};fc=[p.blue;p.orange;p.green];
sc=[p.orange;p.blue;p.green;p.magenta;[87 67 154]/255;[17 153 194]/255];
a=pane(f,1,[56 291 204 110]);
h=barh(a,d.fibres,.76,'stacked','EdgeColor','none');
for j=1:3,h(j).FaceColor=fc(j,:);end
set(a,'YDir','reverse','YTick',1:6,'YTickLabel',p.sources,'YLim',[.45 6.55],...
    'YGrid','off','XGrid','on','XLim',[0 34],'XTick',0:5:30);
xlabel(a,'Number of specimens');key(a,h,fib,3);
for j=1:6
 x=0;
 for k=1:3
  n=d.fibres(j,k);
  if n>0,text(a,x+n/2,j,num2str(n),'HorizontalAlignment','center','Color','white','FontWeight','bold');end
  x=x+n;
 end
 text(a,x+.45,j,sprintf('%d series',d.series(j)),'FontSize',8.8);
end
a=pane(f,2,[316 291 215 110]);h=gobjects(1,6);
for j=1:6
 for k=1:3
  xy=d.geometry{3*j-3+k};
  if ~isempty(xy),dots(a,xy,sc(j,:),sh{k},18);end
 end
 h(j)=dots(a,[nan nan],sc(j,:),'o',22);
end
set(a,'XLim',[92 318],'XTick',100:50:300,'YLim',[.95 8.1],'YTick',2:2:8,'XGrid','on');
xlabel(a,'Steel-tube diameter, {\itD} (mm)');ylabel(a,'Wall thickness, {\itt}_{s} (mm)');
L=legend(a,h,p.sources,'Location','northeast','Box','off','NumColumns',3,'FontSize',8.8,'TextColor',p.dark);
L.ItemTokenSize=[10 8];L.Box='on';L.Color='white';L.EdgeColor='none';
a=pane(f,3,[56 162 204 85]);
labs={'Tao C','Che C','Lu C','Ding C','Lu G','Mohammed C','Wei C','Wei B'};
ss=[5 1 3 2 3 4 6 6];ff=[1 1 1 1 2 1 1 3];
dx=[6 -6 6 -6 6 -6 -6 6];dy=[80 45 30 -140 0 40 -55 0];
for i=1:8
 xy=d.frp{i};dots(a,xy,sc(ss(i),:),sh{ff(i)},20);
 if dx(i)>0,align='left';else,align='right';end
 text(a,xy(1)+dx(i),xy(2)+dy(i),labs{i},'FontSize',8.8,'HorizontalAlignment',align);
end
set(a,'XGrid','on','XLim',[75 295],'YLim',[2000 5250],'XTick',100:50:250,'YTick',2000:1000:5000);
ylabel(a,'FRP strength, {\itf}_{f} (MPa)');xlabel(a,'FRP modulus, {\itE}_{f} (GPa)');
a=pane(f,4,[316 162 215 85]);
set(a,'XScale','log','YScale','log','XLim',[.0055 1],'YLim',[.14 14],'XGrid','on',...
    'XMinorGrid','off','YMinorGrid','off','YTick',[.3 1 3 10],'YTickLabel',{'0.3','1','3','10'},...
    'XTick',[.01 .1 1],'XTickLabel',{'0.01','0.1','1'});
for j=1:6
 for k=1:3
   xy=d.index{3*j-3+k};
   if ~isempty(xy),dots(a,xy,sc(j,:),sh{k},15);end
 end
end
for j=1:3,h(j)=dots(a,[nan nan],p.dark,sh{j},22);end
key(a,h(1:3),fib,3);
xlabel(a,'Relative jacket stiffness, χ_{E}');ylabel(a,'Confinement index, ξ_{f}');
a=pane(f,5,[56 33 204 84]);
h=barh(a,d.control,.73,'stacked','EdgeColor','none');h(1).FaceColor=[.76 .82 .87];h(2).FaceColor=p.green;
set(a,'YDir','reverse','YTick',1:6,'YTickLabel',p.sources,'YLim',[.45 6.55],...
    'YGrid','off','XGrid','on','XLim',[0 17.2],'XTick',0:3:15);
xlabel(a,'Matched groups');key(a,h,{'One thickness','Multiple thicknesses'},2);
for j=1:6,text(a,sum(d.control(j,:))+.25,j,sprintf('%d differences',d.pairs(j)),'FontSize',8.8);end
a=pane(f,6,[336 33 195 84]);
nt=sum(d.fibres,2);matrix(a,d.eligible./nt,string(d.eligible)+" / "+string(nt),[0 1],...
 {'Ding','Hassanein','Tao'},p.sources,0);
xlabel(a,'Eligible specimens / source total');
end

function matrix(a,v,txt,lim,cols,rows,ang)
[n,m]=size(v);
set(a,'YDir','reverse','YTick',1:n,'YTickLabel',rows,'YLim',[.5 n+.5],...
    'XTick',1:m,'XTickLabel',cols,'XLim',[.5 m+.5],'XTickLabelRotation',ang,...
    'YGrid','off','XGrid','off','TickLength',[0 0]);
for i=1:n
 for j=1:m
   val=min(1,max(0,(v(i,j)-lim(1))/diff(lim)));
   color=ramp(val);
   patch(a,j+[-.5 .5 .5 -.5],i+[-.5 -.5 .5 .5],color,'EdgeColor','white','LineWidth',.8)
   ink=[.04 .11 .16];if val>.56,ink=[1 1 1];end
   text(a,j,i,char(txt(i,j)),'HorizontalAlignment','center','FontSize',8.9,'Color',ink)
 end
end
end

function c=ramp(x)
c=interp1([0 .5 1],[239 246 249;118 189 202;9 68 116]/255,x);
end

function scale(a,lim,lab)
p=a.Position;f=a.Parent;
b=axes(f,'Units','points','Position',[p(1)+p(3)+5 p(2) 6 p(4)],...
 'NextPlot','add','Box','off','XColor','none','XLim',[0 1],'YLim',lim,...
 'TickLength',[0 0],'YTick',lim,'YAxisLocation','right','FontSize',8.8,...
 'YColor',[.095 .16 .23],'LineWidth',.5,'Tag','ContinuousScale');
t=linspace(lim(1),lim(2),81);
for i=1:80
 patch(b,[0 1 1 0],[t(i) t(i) t(i+1) t(i+1)],ramp((i-.5)/80),'EdgeColor','none');
end
ylabel(b,lab,'FontSize',9.1);
end

function sourceEffects(f,d,p)
a=pane(f,1,[52 243 169 134]);
matrix(a,log10(d.MAPE),compose('%.1f',d.MAPE),[.7 2.2],p.sources,p.names,32);
scale(a,[.7 2.2],'log_{10} MAPE (%)');
a=pane(f,2,[316 243 215 134]);
set(a,'XLim',[.7 6.3],'XTick',1:6,'XTickLabel',p.sources,'XTickLabelRotation',32,...
   'YScale','log','YMinorGrid','off','YLim',[6 185],'YTick',[10 20 50 100 150],'YTickLabel',{'10','20','50','100','150'});
Y=[p.blue;p.blue;p.orange;p.orange];ls={'--o','-o','--s','-s'};h=gobjects(1,4);
for j=1:4
 xy=d.inner{j};fc='white';if mod(j,2)==0,fc=Y(j,:);end
 h(j)=plot(a,xy(:,1),xy(:,2),ls{j},'LineWidth',1.1,'MarkerSize',4,'Color',Y(j,:),'MarkerFaceColor',fc);
end
ylabel(a,'Omitted-source MAPE (%)');
key(a,h,{'Raw, random folds','Raw, source folds','Mem., random folds','Mem., source folds'},2);
a=pane(f,3,[40 47 220 134]);
h=columns(a,d.bars,[p.blue;p.orange;p.green;p.magenta],p.infer,24);
key(a,h,{'79, random','79, source','52, random','52, source'},2);
ylim(a,[0 42]);ylabel(a,'MAPE (%)');
a=pane(f,4,[322 47 205 134]);set(a,'XGrid','on','XLim',[0 8000],'YLim',[0 8000],...
    'XTick',0:2000:8000,'YTick',0:2000:8000);
ref(a,[0 8000],[0 8000]);
h(2)=dots(a,d.parity{2},p.orange,'s',22);h(1)=dots(a,d.parity{1},p.blue,'o',17);
key(a,h(1:2),p.infer(1:2),2);
xlabel(a,'Measured capacity (kN)');ylabel(a,'Predicted capacity (kN)');
end

function identities(f,d,p)
a=pane(f,1,[52 394 169 117]);
z=log10(max(d.errors,1e-16));txt=string(compose('%.3f',d.errors));txt(d.errors==0)="0";
matrix(a,z,txt,[-16 1],{'Geometry','Stress','FRP basis','Both moduli'},p.names,28);
scale(a,[-16 1],'log_{10} max. error');
pos=[311 394 220 117;39 216 220 117;311 216 220 117];
for j=2:4
 a=pane(f,j,pos(j-1,:));
 set(a,'XTick',1:7,'XLim',[.45 7.55],'XTickLabel',p.names,'XTickLabelRotation',31);
 if j==2,ylabel(a,'Length scaling error (%)');elseif j==3,ylabel(a,'FRP rescaling error (%)');else,ylabel(a,'FRP-thickness elasticity');end
 lims=[-88 34;-38 100;-2.3 1.5];ylim(a,lims(j-1,:));
 yline(a,0,'-','Color',p.grey,'LineWidth',.7);
 for i=1:7
   xy=d.clouds{j}{i};scatter(a,xy(:,1),xy(:,2),8,p.rep(i,:),'filled','MarkerEdgeColor','none');
   if j==4,plot(a,[i-.21 i+.21],repmat(median(xy(:,2)),1,2),'k-','LineWidth',1.45);end
 end
end
a=pane(f,5,[39 35 220 119]);set(a,'XLim',[-.5 81],'YLim',[-.35 .88],'XTick',0:20:80);
yline(a,0,'-','Color',p.grey,'LineWidth',.7);
h(1)=dots(a,d.clouds{5}{1},p.blue,'o',17);h(2)=dots(a,d.clouds{5}{2},p.orange,'s',15);
key(a,h,{'{\itE}_{s}','{\itE}_{f}'},2);
xlabel(a,'Held-out specimen index');ylabel(a,'Local modulus elasticity');
a=pane(f,6,[311 35 220 119]);set(a,'XGrid','on','XLim',[-1.5 2.1],'YLim',[-1.5 2.1],'YTick',-1.5:.5:2);
xy=d.clouds{6}{1};scatter(a,xy(:,1),xy(:,2),10,p.green,'filled','MarkerEdgeColor','none');ref(a,[-1.5 2.1],[-1.5 2.1]);
xlabel(a,'Elasticity at {\ith} = 10^{-3}');ylabel(a,'Elasticity at {\ith} = 10^{-4}');
end

function reference(f,d,p)
labs=[p.names([1 4 6]) {'Mem. {\itN}'}];c=[p.rep([1 4 6],:);p.green];
a=pane(f,1,[45 360 215 116]);h=columns(a,d.bars{1},c,{'CFRP, 68 tested','All fibres, 77 tested'},0);
key(a,h,labs,4,1,8.8);ylim(a,[0 5]);ylabel(a,'Random-test MAPE (%)');
for j=1:4
 for i=1:2
  text(a,h(j).XEndPoints(i),h(j).YData(i)+.25,sprintf('%.1f',h(j).YData(i)),...
      'HorizontalAlignment','center','FontSize',8.8);
 end
end
positions=[311 360 220 116;45 202 215 116;311 35 220 113];
names={'Source-weighted MAPE (%)','Gain MAE (kN)','Hu test MAPE (%)'};
ids=[2 3 6];tops=[46 480 48];
for i=1:3
 a=pane(f,ids(i),positions(i,:));y=d.bars{ids(i)};
 for j=1:4,bar(a,j,y(j),.68,'FaceColor',c(j,:),'EdgeColor','none');end
 set(a,'XTick',1:4,'XTickLabel',labs,'XLim',[.45 4.55],'YLim',[0 tops(i)]);
 ylabel(a,names{i});
 for j=1:4,text(a,j,y(j)+.055*tops(i),sprintf('%.1f',y(j)),'HorizontalAlignment','center','Margin',.4,'BackgroundColor','white');end
end
a=pane(f,4,[311 202 220 116]);h=columns(a,d.bars{4},c,{'CFRP, random','All, random','All, source'},0);
key(a,h,labs,4,1,8.8);ylim(a,[0 106]);ylabel(a,'Empirical coverage (%)');
yline(a,90,'--','Color',p.dark,'LineWidth',.8);
for j=1:4
 text(a,h(j).XEndPoints(3),h(j).YData(3)+5,sprintf('%.0f',h(j).YData(3)),...
  'HorizontalAlignment','center','FontSize',8.8);
end
a=pane(f,5,[56 35 204 113]);
set(a,'YDir','reverse','YTick',1:6,'YTickLabel',p.sources,'YLim',[.45 6.55],...
    'YGrid','off','XGrid','on','XScale','log','XLim',[8 165],'XMinorGrid','off','XTick',[10 20 50 100],...
    'XTickLabel',{'10','20','50','100'});
for j=1:6,plot(a,d.pairs(j,:),[j j],'-','Color',p.grey,'LineWidth',1.05);end
h(1)=dots(a,[d.pairs(:,1) (1:6)'],p.orange,'s',28);
h(2)=dots(a,[d.pairs(:,2) (1:6)'],p.green,'^',29);
key(a,h(1:2),labs(3:4),2);
xlabel(a,'Omitted-source MAPE (%)');
end

function coverage(f,d,p)
labels={'All, random','CFRP, random','All, source'};
pos=[43 220 217 151;311 220 218 151;43 39 217 136];
yl={'Empirical coverage (%)','Mean relative interval width','Omitted-source coverage (%)'};
for i=1:3
 a=pane(f,i,pos(i,:));labs=labels;ang=0;
 if i==3,labs=p.sources;ang=29;end
 h=columns(a,d.bars{i},p.model(1:2,:),labs,ang);ylabel(a,yl{i});
 key(a,h,p.infer(1:2),2);
 if i==2,ylim(a,[0 .4]);else,ylim(a,[0 106]);yline(a,90,'--','Color',p.dark,'LineWidth',.8);end
 if i==3
  for k=1:2
   loc=h(k).XEndPoints(h(k).YData==0);
   for z=loc,text(a,z,4.5,'0','Color',p.model(k,:),'HorizontalAlignment','center');end
  end
 end
end
a=pane(f,4,[311 39 218 136]);
set(a,'XLim',[4.55 25.45],'YLim',[73 100],'XTick',5:5:25,'YTick',75:5:95);
xlabel(a,'Calibration sample count');ylabel(a,'Attainable rank fraction (%)');
xline(a,[14 16],':','Color',p.grey,'LineWidth',.9);
s={'-o','-s','-^'};col=[p.blue;p.orange;p.green];
for k=1:3
 xy=d.rank{k};h(k)=plot(a,xy(:,1),xy(:,2),s{k},'Color',col(k,:),...
    'LineWidth',1.05,'MarkerFaceColor','white','MarkerSize',4.2);
 if k>1
    invalid=5:xy(1,1)-1;
    plot(a,invalid,repmat(81-2*k,size(invalid)),'x','Color',col(k,:),'MarkerSize',4.3,'LineWidth',.9);
 end
end
key(a,h,{'80%','90%','95%'},2);
end

function comparisons(f,d,p)
ns={'Ding (2018)','Hassanein (2023)','Tao (2007)'};
pos=[76 237 184 154;349 237 181 154;76 44 184 148];hi=[20 83 138];
for i=1:3
 a=pane(f,i,pos(i,:));y=d.bars{i};
 cols=[.24 .32 .39;p.model;p.ochre;p.dark];
 for j=1:7,barh(a,j,y(j),.73,'FaceColor',cols(j,:),'EdgeColor','none');end
 set(a,'XGrid','on','YGrid','off','YDir','reverse','YTick',1:7,...
     'YTickLabel',[ns(i) p.infer {'Mechanical fit','Reference {\itM}'}],...
     'YLim',[.45 7.55],'XLim',[0 hi(i)],'YTickLabelRotation',0);
 xlabel(a,'Matched-specimen MAPE (%)');
 for j=1:7,text(a,y(j)+hi(i)*.016,j,sprintf('%.1f',y(j)),'FontSize',8.8,'Margin',.4,'BackgroundColor','white');end
end
a=pane(f,4,[316 44 214 148]);family(a,d.bars{4},p);ylim(a,[0 45]);ylabel(a,'Hu test MAPE (%)');
end

function gains(f,d,p)
a=pane(f,1,[44 244 216 155]);
set(a,'XGrid','on','XLim',[-45 920],'YLim',[-270 940],'XTick',0:200:900);
xline(a,0,':','Color',p.grey,'LineWidth',.75);yline(a,0,':','Color',p.grey,'LineWidth',.75);
ref(a,[0 920],[0 920]);rep=[1 6 7];marks={'o','s','^'};
for i=3:-1:1,h(i)=dots(a,d.gain{i},p.rep(rep(i),:),marks{i},21);end
key(a,h,p.names(rep),1);
xlabel(a,'Measured gain (kN)');ylabel(a,'Predicted gain (kN)');
a=pane(f,2,[318 244 212 155]);family(a,d.bars{1},p);ylim(a,[0 480]);ylabel(a,'Gain MAE (kN)');
a=pane(f,3,[44 44 216 144]);family(a,d.bars{2},p);ylim(a,[0 106]);ylabel(a,'Gain-sign agreement (%)');
a=pane(f,4,[318 44 212 144]);
set(a,'XGrid','on','XLim',[.103 .231],'YLim',[1010 1600],'XTick',.12:.02:.22);
styles={'-','--','-.'};
for i=1:3
 xy=d.curves{i};h(i)=plot(a,xy(:,1),xy(:,2),styles{i},'Color',p.rep(rep(i),:),'LineWidth',1.3);
end
h(4)=dots(a,d.tests{1},[.05 .08 .12],'o',34);
key(a,h,[p.names(rep) {'Tests'}],4,1,8.8);
xlabel(a,'Total FRP thickness (mm)');ylabel(a,'Capacity (kN)');
end
