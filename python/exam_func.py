def classify(width):
    if width < 150:
        return"小装甲板"
    else:
        return"大装甲板"

def average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total/len(numbers)


print(classify(225))
print(f"{average([225, 135, 160]):.1f}")
