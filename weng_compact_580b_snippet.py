from numpy import*
X=sort([roll(X,divmod(i,3),(0,1))for i in r_[:9]],0)[2:7].sum(0)
W=where(X>mean(X)+std(X));v,u=where(X>-1)-mean(W,1)[:,None];d,e=cov(W)[0];d+=12;s=d**.5/5.8
a,b=[.8**(c_[-5:6:5]-Z/s)**2 for Z in(v,u-e/d*v)];y,x=reshape(gradient(X),(2,-1))
p=argmin((frombuffer(b"{Z9QV(%'r8W(Nds!(Sv zHo+{B~!hbE81+&&wbzO/f) ge;YI##FNwp;sbh(+ Y,#VO r`dC/#s<a(W9~F('b(-6flI<)${/}855|sm-y$E=n_>$p!G.) />|5y9=%K*~'j)kl->$'D+we|S(*AA>!h<w,KBuf|#~SB wPz({bN wgmKw]Y2yFS&t1n*bsH$r!K=f$*?ot8TkE:*/7f +!]+","I")//5**c_[:10]%5-2)@ravel(a*maximum(0,[y,-y,x,-x,y+x,y-x])[:,None]@b.T)**.5)