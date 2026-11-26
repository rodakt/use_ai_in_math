M = Manifold(4, 'M', structure='Lorentzian')
X.<t,r,th,ph> = M.chart(r't r:(0,+oo) th:(0,pi):\theta ph:(0,2*pi):\phi')
m = var('m'); assume(m > 0)
g = M.metric()
g[0,0] = -(1 - 2*m/r)
g[1,1] = 1/(1 - 2*m/r)
g[2,2] = r^2
g[3,3] = r^2*sin(th)^2
print(g.display())

Ric = g.ricci()
print("Ricci == 0:", all(Ric[i,j].expr().simplify_full() == 0
                          for i in range(4) for j in range(4)))
print("R scalar:", g.ricci_scalar().expr())

Riem = g.riemann()                 # R^a_{bcd}
Rdown = Riem.down(g)               # R_{abcd}
Rup = Rdown.up(g)                  # R^{abcd}
K = Rdown.contract(0, 1, 2, 3, Rup, 0, 1, 2, 3)
print("Kretschmann:", K.expr().simplify_full())
