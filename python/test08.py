sizes =[(135,45),(155,25),(180,20)]
total = 0
for w,h in sizes:
    total += w*h
area = total/len(sizes)
if area > (7425+12375)/2:
    print("更接近大装甲板")
else:
    print("更接近小装甲板")
