sizes = [(135, 55), (225, 55), (110, 40), (225, 55), (135, 55)]
total = 0
for w,h in sizes:
    total += w*h
avg= total/len(sizes)
print(f"平均面积{avg}mm²")
if avg < (7425+12375)/2:
    print("更接近小装甲板")
else:
    print("更接近大装甲板")
