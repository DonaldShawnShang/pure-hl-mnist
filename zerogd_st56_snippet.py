from numpy import*
r,M=roll,X
for k in 0,1:M=M+r(M,1,k)+r(M,-1,k)
y,x=[r(M,-1,k)-r(M,1,k)for k in(0,1)]
a,b=[.76**(mean(z)+c_[:4]*4-r_[7:35])**2 for z in where(M>M.max()/2)]
Z=a@[y*y-x*x,2*y*x,y*y+x*x,6*y,6*x]@b.T
p=argmin((reshape(divmod(r_[*b"45:3BB9?9BB:@@.;5:;A6;=C4;56<B34CC;3:;;B;3I=5B:;;<B;:;A;SKPJ&4<FC;A4<C:HPI:3:::C.:;555CB:44<C;5AJ53O5B;C-.5CQ3A/:;:H4+CB-4<49<5.6<BAC:<B%:342;;HJ3<<;I;A;=4;5;:.GA;=354;,4BI-5:43<:97(4J:@B<<6.2B;BCA;<-C5;;A3B3I;44AC;DB;4;3;;<@GNA<C;J;,45-:<CH9<-:;:;6C;::;:<=>A>54;45:B:B;<A44DCB=;:"]-35,7),(10,56))-3)@r_[Z[:3].flat,Z[3:,::3,::3].flat])