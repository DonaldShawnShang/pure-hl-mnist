from numpy import*
r,Y,U=roll,*mgrid[:28,:28]
S=sort([r(X,(i//3-1,i%3-1),(0,1))for i in r_[:9]],0);M=clip(X,S[2],S[6])
for k in 0,1:M=M+r(M,1,k)+r(M,-1,k)
Q=M*(M>M.max()/3);m=Q.sum()+1e-9
v,u=[Z-sum(Q*Z)/m for Z in(Y,U)];w=sum(Q*v*v)/m+1;s=clip(w**.5/5.6,.7,1.4)
a,b=[.76**(c_[-6:7:4][:,None]-Z/s)**2 for Z in(v,u-clip(sum(Q*u*v)/m/w,-.6,.6)*v)]
y,x=[r(M,-1,k)-r(M,1,k)for k in(0,1)]
p=argmin((reshape(divmod(r_[*b"<>B;4;IBA9;;:A:=DC82C4;;G;C;<B;;;<=(B/.77;<<C=HAH:63-3;D68:2:5:;;?BF<J4=:DC4335<5A25I4A99;;<B-<A;N@::;F9<J3459;3;E<->5<B==;E5;;;BA4C3C5,G@9:4@7PA4373JD73-.4<;;3@&H<B+:<;-IB<0H3C5>BC<5@B;G;:B4I<@B6B6.B5-M;;<.';9:;$B;B:=B4H64'45/BQQ9<<-?@3MH5J<C4QA;6:5:A'3/JC<9:,9B;8B(5J;<PA9,A3C;;J<=:JCB(<2BC5C42I5::5&:=5,II5;94;<3G><DR>A-+11.Q;=D-944BBH43BK:?BGJ.?P<+8>C;6(B4;?;K4Q.;5;CAG?B>.6$;.ABP;A;A56C54/766AKHBGHBC:A;;19439<;6-::8A5&?;@JB5-:.4))17:36B5@KB?:8A/0D;AIEO:955;55>INQ955:-I=M>5<"]-35,7),(10,96))-3)@ravel(einsum("cij,yij,xij->cyx",maximum(0,[y,-y,x,-x,y+x,y-x]),a,b)**.5))