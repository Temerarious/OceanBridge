import json
BOX=dict(all=(-14458,5290,-6522,16810)); C=254; DES=(-10874,11434,-8314,12970); R_=6
REST={tuple(c) for c in json.load(open('isle/restcells.json'))}
INNER={(x,y) for x,y in REST if x*C>=DES[0]+R_ and (x+1)*C<=DES[2]-R_ and y*C>=DES[1]+R_ and (y+1)*C<=DES[3]-R_}   # the desert's own cells stay
ALL=REST-INNER; WIDE=REST
def cells(t): return ALL
def at(p,S=ALL): return (int((p[0]-10850)//C),int((p[1]+9090)//C)) in S
