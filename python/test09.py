#count = 0
#while count < 3:
#    print(f"第{count+1}次")
#    count +=1
big,small = 0,0
while True:
    w = int(input( "请输入装甲板宽度mm(输入0结束):"))
    if w == 0:
        break
    if w < 0:
        print("宽度不能为负数")
        continue
    if w >= 150:
        big += 1
    else:
        small += 1
print(f"大装甲板{big}个，小装甲板{small}个")

