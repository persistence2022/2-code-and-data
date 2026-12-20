function out = theory_pi_features(x)
arguments
    x (:,9) double
end
assert(all(isfinite(x),'all') && all(x>0,'all'),'Positive finite inputs required.');
D=x(:,1);ts=x(:,2);L=x(:,3);Tf=x(:,4);fy=x(:,5);fc=x(:,6);
ff=x(:,7);Ef=x(:,8);Es=x(:,9);d=D-2*ts;
assert(all(d>0),'Steel inner diameter must be positive.');
out.C=pi/4*d.^2.*fc/1000;
out.S=sqrt(2.92)*pi*d.*ts.*fy/1000;
out.J=1.7*pi*d.*Tf.*ff/1000;
out.M=out.C+out.S+out.J;
out.Nref=D.^2.*fc/1000;
out.Pi7=log([ts./D,L./D,Tf./D,fy./fc,ff./fc,Ef./fc,Es./fc]);
out.Pi9=[out.Pi7,log(D),log(fc)];
out.Membrane6=log([ts./D,L./D,fy./fc,Es./fc,Tf.*ff./(D.*fc),Tf.*Ef./(D.*fc)]);
out.Compact5=[log(out.S./out.C),log(out.J./out.C),log(Ef.*Tf./(Es.*ts)),log(D./ts),log(L./D)];
end
