# v16 extra data: college, coding interview, GK, fix wrong answers
EXTRA = [
 ("motivation venum", "un goal nyabagam vechuko nee mudiyum daily konjam munneru"),
 ("motivation sollu", "kashtam vandhalum vidaadha un muyarchi dhaan un vetri"),
 ("biryani na enna", "biryani na arisi masala kari illa kaai vechu seira swaadhaana saapadu"),
 ("biryani eppadi seiradhu", "arisi vegavechu masala serthu dum la vecha biryani ready"),
 ("photosynthesis na enna", "photosynthesis na chedi sunlight thanni kaathu vechu saapadu thayarikuradhu"),
 ("computer na enna", "computer na data vaangi process panni result kodukura electronic machine"),
 ("internet na enna", "internet na ulagam muzhukka computer ellam connect panna network"),
 ("ai na enna", "ai na machine ku manushan madhiri yosika kathukodukura technology"),
 ("machine learning na enna", "machine learning na data la irundhu computer ae kathukuradhu"),
 ("data science na enna", "data science na data va analyse panni useful information edukuradhu"),
 ("python na enna", "python na easy ah kathukalam nu ellarum use pandra programming language"),
 ("java na enna", "java na app website ellathukum use pandra programming language"),
 ("javascript na enna", "javascript na website ku uyir kodukura programming language"),
 ("react na enna", "react na website ui create panna use pandra javascript library"),
 ("database na enna", "database na information ah safe ah save panni veikura edam"),
 ("sql na enna", "sql na database la data edukka use pandra language"),
 ("api na enna", "api na rendu software pesikura vazhi"),
 ("github na enna", "github na code save panni share pandra website"),
 ("interview ku eppadi prepare pandradhu", "basic clear pannu project solla practice pannu confident ah iru"),
 ("resume eppadi ready pandradhu", "skills project experience clear ah oru page la ezhudhu"),
 ("job eppadi theduradhu", "linkedin naukri la daily apply pannu skill improve pannu"),
 ("exam ku eppadi padikuradhu", "daily konjam padichu notes ezhudhi revision pannu"),
 ("time management eppadi", "mukkiyamana vela first pannu phone time kammi pannu"),
 ("english eppadi kathukuradhu", "daily pesi pazhagu english padam paaru bayapadaama pesu"),
 ("coding eppadi start pandradhu", "html css javascript la start pannu daily practice pannu"),
 ("website eppadi create pandradhu", "html structure css design javascript function sertha website ready"),
 ("app eppadi create pandradhu", "idea plan pannu design pannu code ezhudhi test pannu"),
 ("india capital enna", "india oda capital new delhi"),
 ("tamil nadu capital enna", "tamil nadu oda capital chennai"),
 ("thanni formula enna", "thanni oda formula h2o"),
 ("sunrise enga varum", "sooriyan kizhakku la udhikum"),
 ("moon na enna", "moon na bhoomi ya suthi varra natural satellite"),
 ("earth na enna", "earth na naam vaazhra planet"),
 ("cricket na enna", "cricket na bat ball vechu aadra famous game"),
 ("football na enna", "football na kaal la ball adichu goal podra game"),
 ("health eppadi paathukuradhu", "nalla saapidu daily exercise pannu nalla thoongu"),
 ("money eppadi save pandradhu", "selavu kammi pannu maasam konjam save pannu"),
 ("business eppadi start pandradhu", "idea select pannu customer yaaru nu purinju chinna dha start pannu"),
 ("youtube channel eppadi valarkuradhu", "daily nalla video podu title thumbnail nalla vechu consistency iru"),
 ("friendship na enna", "friendship na nambikkaiyum anbum serndha uravu"),
 ("family na enna", "family na naam serndhu vaazhra anbana uravugal"),
 ("love na enna", "love na oruthar mela vechura unmaiyana anbu"),
 ("life na enna", "life na anubavam kathukitu munnerura payanam"),
 ("success eppadi varum", "muyarchi porumai consistency irundha success varum"),
 ("failure vandha enna pandradhu", "thappu la irundhu kathuko marubadiyum try pannu vidaadha"),
]
def lines():
    out=[]
    for q,a in EXTRA:
        out.append(f"kelvi {q} badhil {a}")
        out.append(f"kelvi {q} sollu badhil {a}")
    return out
if __name__=="__main__":
    print(len(lines()))
