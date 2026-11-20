big = 0 #数有几个大的
small =0 #数有几个小的
for w,h in [(155,25),(168,20),(100,100)]:
    if w*h > 7500:
        big += 1
    else:
        small +=1
print(f"大装甲板{big}个,小装甲板{small}个")