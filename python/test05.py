for w,h in [(135,55),(225,55),(110,40)]:
    area = w*h
    if w > 7500:
        print(f"{w}*{h}mm² 面积{area}mm² → 大装甲板")
    else:
        print(f"{w}*{h}mm² 面积{area}mm² → 小装甲板")
