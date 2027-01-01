import json,sys
g=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2]))
pairs=[("2 mm stored",g["at_2mm"]["stored_2mm_in_6mm"]["new"][:1],r["2 mm stored"]),("2 mm aligned",g["at_2mm"]["aligned_2mm_in_6mm"]["new"][:1],r["2 mm aligned"]),
("1 mm new",g["shared"]["new"][:2],r["1 mm new people"]),("best third",g["thirds"]["best"][:2],r["best third"]),("worst third",g["thirds"]["worst"][:2],r["worst third"])]
for k,a,b in pairs: print(k,[round(x,6) for x in a],[round(x,6) for x in b],"largest gap",max(abs(x-y) for x,y in zip(a,b)))
