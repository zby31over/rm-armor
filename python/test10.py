armors = {"英雄":225,"三号步兵":135,"四号步兵":135,"哨兵":225}
#print(armors["英雄"])
#if armors["英雄"] > 150:
#    print("英雄是大装甲板")
#else:
#    print("英雄是小装甲板")
for name,width in armors.items():
    if width > 150:
        print(f"{name} {width}mm → 大装甲板")
    else:
        print(f"{name} {width}mm → 小装甲板")