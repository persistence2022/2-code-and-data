function [N,detail] = benchmark_capacity(model,D,ts,Tf,fy,fc,F,family)
d=D-2*ts; Ac=pi*d^2/4; As=pi*(D^2-d^2)/4;
Af=pi*((D+2*Tf)^2-D^2)/4; Asc=Ac+As;
detail=struct('Ac',Ac,'As',As,'Af',Af,'Gamma',NaN,'Frp',NaN);
if any(~isfinite([D,ts,Tf,fy,fc,F])) || any([d,ts,Tf,fy,fc,F]<=0)
    N=NaN;return
end
switch string(model)
    case "representation"
        piB=3.1415926; bu=sqrt(1+(3.4-1)^2/3);
        N=1e-3*(piB*d^2*fc/4+bu*piB*d*ts*fy+1.7*piB*d*Tf*F);
    case {"Hassanein2023","HassaneinLiteral"}
        if string(family)=="CFRP", C=2.1253;p=.929;
        elseif string(family)=="GFRP",C=1.2022;p=.85;
        else,N=NaN;return;end
        gamma=min(1,max(.85,1.85*d^(-.135)));
        frp=C*sqrt(fy*F)*(D/sqrt(ts*Tf))^(-p);
        fcc=gamma*fc+2.86*frp;
        if string(model)=="HassaneinLiteral",fcc=gamma*fcc+2.86*frp;end
        N=1e-3*(As*fy+Ac*fcc);detail.Gamma=gamma;detail.Frp=frp;
    case "Tao2007"
        N=1e-3*(fc*Asc+1.02*As*fy*Asc/Ac+1.15*Af*F);
    case "Ding2018"
        N=1e-3*(Ac*fc+1.7*As*fy+1.7*Af*F);
    otherwise,error('Unknown model %s',model)
end
end
