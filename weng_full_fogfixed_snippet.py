from numpy import*
r,Y,U=roll,*mgrid[:28,:28]
S=sort([r(X,(i//3-1,i%3-1),(0,1))for i in r_[:9]],0);M=clip(X,S[2],S[6])
for k in 0,1:M+=r(M,1,k)+r(M,-1,k)
M-=M.min();Q=M*(M>M.max()/3);m=Q.sum()+1e-9
v,u=[Z-sum(Q*Z)/m for Z in(Y,U)];w=sum(Q*v*v)/m+1;s=clip(w**.5/5.6,.7,1.4)
a,b=[.76**(c_[-6:7:4][:,None]-Z/s)**2 for Z in(v,u-clip(sum(Q*u*v)/m/w,-.6,.6)*v)]
y,x=[r(M,-1,k)-r(M,1,k)for k in(0,1)]
p=argmin((reshape(divmod(r_[*b"<>B;4;IBA9:;;A:5<C82C4;;G;C<<B;;;==/B/./7B<;C>HA;:54,3;<69@9:52;;?BF<C4=:=D43:5<5A25I4A@::;<B-<A;N@::;F9<J3;59;::D<5=5<A==;E5;;;BA4C,C'-G:GO-@0B;437:JD):-&BJ;;3@&H5B+H<;;;;C0O,B5>BC<5N;;G-:B4I<@B6B5/B5-M;<<'.;9;;$B;I9>B4H55'46/BRQ:=;4@@4MG<A=B;Q@;6:73A'3.LC<::+:A;8A'4I;BCA9,93B;;I=6;CBJ'<2;C4C49H5,:6&3>5,IC4;94;<3G><DR>A4211'C:=D4@34;BH4:BK:?B@J.?P=+8>JB6(B4<?BK4Q.:5;C:G?B>.6+;.ABP;A;A56C54/766AKA;GHBC:A;;19438<;6-::8G5&@;?JB5-:.4)017336B5ADB8:8A/0D;AIEO:95<;4<>IGQ955:-I=M>5<"]-35,7),(10,96))-3)@ravel(einsum("cij,yij,xij->cyx",maximum(0,[y,-y,x,-x,y+x,y-x]),a,b)**.5))