import os
files = []
'''
for dirname, _, filenames in os.walk('C:/Users/11589/PycharmProjects/PythonProject1/datasets/Animals-10/raw-img'):
    for filename in filenames:
        files.append(os.path.join(dirname, filename))

for f in files[:10]:
    print(f)

print(f"... a total of {len(files)} files listed")
    '''

for root, dirs, filenames in os.walk('C:/Users/11589/PycharmProjects/PythonProject1/datasets/Animals-10/raw-img'):
    #print(root)
    #print(dirs)
    #print(filenames)
    for filename in filenames:
        files.append(os.path.join(root, filename))
for f in files[:10]:
    print(f)
print(f"... a total of {len(files)} files listed")