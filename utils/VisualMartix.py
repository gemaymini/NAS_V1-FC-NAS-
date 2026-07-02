import matplotlib.pyplot as plt
import numpy as np

def drawMartix(martix):
    cubes = np.zeros(martix.shape,dtype=bool)
    colors = np.empty(martix.shape,dtype=str)
    len = martix.shape[0]
    for x in range(len):
        for y in range(len):
            for z in range(len):
                colors[x][y][z] = 'w'
                if(martix[x][y][z]>0):
                    cubes[x][y][z] = True
                    if(martix[x][y][z]==1):
                        colors[x][y][z] = 'r'
                    elif(martix[x][y][z]==2):
                        colors[x][y][z] = 'g'
                    elif(martix[x][y][z]==3):
                        colors[x][y][z] = 'b'
                    elif(martix[x][y][z]==5):
                        colors[x][y][z] = 'c'
                    elif(martix[x][y][z]==7):
                        colors[x][y][z] = 'y'
    ax = plt.figure().add_subplot(projection='3d')
    ax.voxels(cubes, facecolors=colors, edgecolor='k')
    plt.show()
    