def classify(width):
    if width > 150:
        return "大装甲板"
    else:
        return "小装甲板"
armor = {}
while True:
    name = input("请输入车名 ：")
    if name == "":
        break
    width = int(input("请输入宽度 ："))
    armor[name] = width
print(f"一共录入了{len(armor)}台车")
big,small = 0,0
min_w = 9999999999999999
min_name = ""
max_w = 0
max_name = ""
for name, width in armor.items():
    kind = classify(width)
    print(f"{name} {width}mm是{kind}")
    if kind == "大装甲板":
        big += 1
    else:
        small += 1
    #if width > 150:
    #    big += 1
    #    print(f"{name} {width}mm是大装甲板")
    #else:
    #    small += 1
    #    print(f"{name} {width}mm是小装甲板")
    if width > max_w:
        max_w = width
        max_name = name
    if width < min_w:
        min_w = width
        min_name = name
print(f"装甲板最宽的车辆为{max_name},宽度为{max_w}")
print(f"装甲板最小的车辆是{min_name},宽度为{min_w}")
print(f"大装甲板有{big}个")
print(f"小装甲板有{small}个")
def average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total/len(numbers)

avg = average(armor.values())
print(f"平均宽度为{avg:.1f} mm")
