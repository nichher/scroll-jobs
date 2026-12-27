import re,sys
s=open(__file__.rsplit('/',1)[0]+'/mkpub.py').read()
a=s.index("for id,b in dict(");b=s.index("np.savez_compressed(sys.argv[1]")
s=s[:a]+"for b,y in enumerate(range(1950,8700,1350)):\n    r=cut(10500,12650,y,min(y+1450,8710));put(f'U_{b}',X[r],v[r],U,V1,'p4')\n"+s[b:]
exec(compile(s,'u','exec'))
