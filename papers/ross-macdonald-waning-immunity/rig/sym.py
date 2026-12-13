import sympy as sp
S,I,R,Sv,Iv,Ss,Is,Rs,Svs,Ivs,bv,bh,mu,de,r1,r2,mv,A,B,C=sp.symbols('S I R Sv Iv Ss Is Rs Svs Ivs bv bh mu de r1 r2 mv A B C',positive=True)
a=mu+de+r1; m2=mu+r2
# equilibrium relations used to eliminate Lh, Lv, and fix Is, Rs, Svs:
Lh=bv*Ivs*Ss+mu*Ss-r2*Rs                 # S-eq
# I-eq: bv Ivs Ss = a Is ; R-eq: r1 Is = m2 Rs ; Iv-eq: bh Svs Is = mv Ivs ; Sv-eq: Lv = bh Svs Is + mv Svs
Lv=bh*Svs*Is+mv*Svs
sub={Is:bv*Ivs*Ss/a, }
f=[Lh-bv*Iv*S-mu*S+r2*R, bv*Iv*S-a*I, r1*I-m2*R, Lv-bh*Sv*I-mv*Sv, bh*Sv*I-mv*Iv]
k=bv*Ivs*Ss/(bh*Svs*Is)
Vd=(1-Ss/S)*f[0]+(1-Is/I)*f[1]+k*((1-Svs/Sv)*f[3]+(1-Ivs/Iv)*f[4])
# limiting system: Sv = Svs+Ivs-Iv (vector total at its limit)
Vd=Vd.subs(Sv,Svs+Ivs-Iv)
X=S-Ss; Y=R-Rs
rem=sp.simplify(-Vd-(mu*X**2/S-r2*X*Y/S))
# impose Iv-eq and I-eq, R-eq
rem=rem.subs({mv:bh*Svs*Is/Ivs}).subs({Rs:r1*Is/m2})
rem=sp.simplify(rem.subs({Is:bv*Ivs*Ss/a}))
aG=bv*Ivs*Ss
# candidate G: x1=S/Ss, x2=I/Is, x3=Sv/Svs, x4=Iv/Ivs ; G = 4 - Ss/S - S*Iv*Is/(Ss*Ivs*I) - Svs/Sv - Sv*I*Ivs/(Svs*Is*Iv)  (negated)
Isv=bv*Ivs*Ss/a; Svv=Svs+Ivs-Iv
Gt=(Ss/S + S*Iv*Isv/(Ss*Ivs*I) + Svs/Svv + Svv*I*Ivs/(Svs*Isv*Iv) - 4)
print('remainder - aG*Gtilde =',sp.simplify(rem-aG*Gt))
