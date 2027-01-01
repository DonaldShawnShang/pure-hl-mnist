from numpy import*
d,f=gradient,fft;u=f.fftfreq(28)
S=sort([roll(X,(i//3-1,i%3-1),(0,1))for i in r_[:9]],0)
M=clip(X,S[2],S[6]);Q=M*(M>M.max()/3);r=r_[-13.5:14]/(Q.sum()+1e-9)
M=f.irfft2(f.rfft2(M)*exp(2j*pi*(c_[u]*sum(r@Q)+u[:15]*sum(Q@r))-8*(c_[u]**2+u[:15]**2)))
p=argmin((reshape(divmod(r_[*b";;;0FF7?AI&4@=6*LC3=C9;<4:68:<<)FFD23N,E?/;;B44B;<2,G=-BH)MMC9<F..;CA3AC-;.S-?K1>&+R4BB+KKA:,B6+6K<A3639LQ,6@J,?D416LQ&G.(<EF(I9I+DD;=8I,/G,/0?L'MO-J@-D;,Q5C.H7F3QN-2C=C::O&&%G7#FLI@@B/F37965G=.PC5:K+?G$S4B;5L$B966:MB+<.Q#;69$QJ3;:Q&,@@6@H/4G<+R<AR/R=1;<<P&&J25&IP+L50+GE-A8D7:3IM3<G;.2=;A-4(<9/L@4F04.N,IE4H;:<;:Q.=M&>99D%@J<B)HH,B&83D:;;%QQ5H<.I29+:N'&>=33<O6I,K;;-B,N5.I'J#4L;A:=G3:5=O)3;/:L71K<:%ML&AJDA*;6;+;K2@SDM&"]-35,7),(10,84))-3)@f.irfftn(M*d(d(M))).T[:,:4].flat[:84])