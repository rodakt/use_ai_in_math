# Local Milnor and Tjurina numbers at the origin via Singular (local ordering ds)
from sage.interfaces.singular import singular
singular.lib("sing.lib")
singular.eval("ring r = 0,(x,y),ds;")
print("m  mu  tau  mu/tau  4/3-2/(3m)  equal")
for m in range(2, 9):
    singular.eval(f"poly f = x^({2*m+1}) + x^{m}*y^({m+1}) + y^({2*m});")
    mu = ZZ(singular.eval("milnor(f);"))
    tau = ZZ(singular.eval("tjurina(f);"))
    # cross-check via standard bases
    mu2 = ZZ(singular.eval("vdim(std(jacob(f)));"))
    tau2 = ZZ(singular.eval("vdim(std(jacob(f)+ideal(f)));"))
    assert mu == mu2 and tau == tau2
    q = QQ(mu) / tau
    t = QQ(4)/3 - QQ(2)/(3*m)
    print(m, mu, tau, q, t, q == t)
