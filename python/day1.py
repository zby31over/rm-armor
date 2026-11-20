
height_mm,width_mm = 55,135
print(height_mm,width_mm)
width_m,height_m =  width_mm/1000,height_mm/1000
print(width_m,"m",height_m,"m")
print(f"宽{width_mm}mm = {width_m:.2f}m")
print(f"高{height_mm}mm = {height_m:.2f}m")
print(f"面积{width_mm * height_mm}mm²")
area_mm2 = int(input("请输入装甲板面积mm²:"))
if area_mm2 > 7500:
    print("大装甲板")
else :
    print("小装甲板")
a = 8
b = 2
c = a+b
d = a-b
e = a*b
f = a/b
print(a,b,c,d,e,f)
