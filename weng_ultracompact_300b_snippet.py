from numpy import*
d,r=gradient,roll;X=X-mean(X)
for k in 0,1:X=r(X,-int(mean(where(X>0)[k])),k);X=X+r(X,1,k)
p=argmin((frombuffer(b"q^J8xO{ANym1uXC$Pxm x~w&8jg a1G3{>,BjM9*vIF5uYT2W$_D_ <<oT%F*%L.s/m#}YI$6#WAiPE/v'151%9;o_38r^,;H%~)","I")//5**c_[:10]%5-2)@fft.irfftn(X*d(d(X))).T[:3,:3,0].flat[:25])