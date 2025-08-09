import cv2
import numpy as np
import matplotlib.pyplot as plt


def non_maximum_suppression(R):
    mask = np.zeros((R.shape[0], R.shape[1]))
    zeros_arr = np.zeros(R.shape[1])
    for i in range(1):
        R = np.vstack([zeros_arr, R])
        R = np.vstack([R, zeros_arr])
    padded_R = np.zeros((R.shape[0], R.shape[1]+1+1))
    #print(R)
    for i in range(padded_R.shape[0]):
        padded_R[i] = np.pad(R[i],(1,1), 'constant', constant_values=(0,0))
    
    sizeX, sizeY = padded_R.shape
    for m in range(1, sizeX - 1):
        for n in range(1, sizeY - 1): 
            #print(padded_R[m,n])
            curr = True
            for k in range(m-1,m+2):
                for l in range(n-1,n+2):
                    if k!= m and l !=n:
                        if(padded_R[m,n]<= padded_R[k,l]):
                            curr = False
            if curr:
                mask[m-1,n-1]=1
    return mask


def harris_corner(im):

    # step 0: convert RGB to gray-scale image
    im_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    # step 1: compute image gradient using Sobel filters
    # https://opencv24-python-tutorials.readthedocs.io/en/latest/py_tutorials/py_imgproc/py_gradients/py_gradients.html
    I_x = cv2.Sobel(im_gray,cv2.CV_64F,1,0,ksize=5)
    I_y = cv2.Sobel(im_gray,cv2.CV_64F,0,1,ksize=5)
    #change_in_f = (sobelx, sobely)

    # step 2: compute products of derivatives at every pixels
    I_x2 = I_x * I_x
    I_y2 = I_y * I_y
    I_xy = I_x * I_y

    #print(I_x.shape)
    #print(I_xy.shape)
    '''
    print("I_x2")
    print(I_x2)
    print("I_y2")
    print(I_y2)
    print("I_xy")
    print(I_xy)
    '''
    # step 3: compute the sums of products of derivatives at each pixel using Gaussian filter (window size: 5x5, sigma = 1.5) from OpenCV
    S_x2 = cv2.GaussianBlur(I_x2,(5,5),1.5)
    S_y2 = cv2.GaussianBlur(I_y2,(5,5),1.5)
    S_xy = cv2.GaussianBlur(I_xy,(5,5),1.5)
    #print(S_xy[0])
    '''
    print("S_x2")
    print(S_x2)
    print("S_y2")
    print(S_y2)
    print("S_xy")
    print(S_xy)
    print(S_xy.shape)
    '''

    # step 4: compute determinant and trace of the M matrix
    M = np.array([[S_x2,S_xy],[S_xy,S_y2]])
    #print(M.shape)
    det_M = S_x2* S_y2 - (S_xy * S_xy)
    trace_M = S_x2 + S_y2
    #print(trace_M)
    
    #print("det_M")
    #print(det_M)
    #print(det_M.shape)
    #print("trace_M")
    #print(trace_M)
    #print(trace_M.shape)

    # step 5: compute R scores with k = 0.05
    k = 0.05
    R = det_M - k * (trace_M*trace_M)
    #print("traceM squared * k")
    #print(k * trace_M*trace_M)
    #print((trace_M*trace_M).shape)
    #print("R")
    #print(R)
    #print(R.max())
    #print(R.min())
    
    # step 6: thresholding
    # up to now, you shall get a R score matrix with shape [height, width]
    threshold = 0.01 * R.max()
    R[R < threshold] = 0
    
    # step 7: non-maximum suppression
    corner_mask = non_maximum_suppression(R)

    return corner_mask


# main function
if __name__ == '__main__':

    # read the image in data
    # rgb image
    rgb_filename = 'data/000006-color.jpg'
    im = cv2.imread(rgb_filename)
    
    # your implementation of the harris corner detector
    corner_mask = harris_corner(im)
    
    # opencv harris corner
    img = im.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)
    dst = cv2.cornerHarris(gray, 2, 3, 0.04)
    opencv_mask = dst > 0.01 * dst.max()
        
    # visualization for your debugging
    fig = plt.figure()
        
    # show RGB image
    ax = fig.add_subplot(1, 3, 1)
    plt.imshow(im[:, :, (2, 1, 0)])
    ax.set_title('RGB image')
        
    # show our corner image
    ax = fig.add_subplot(1, 3, 2)
    plt.imshow(im[:, :, (2, 1, 0)])
    index = np.where(corner_mask > 0)
    plt.scatter(x=index[1], y=index[0], c='y', s=5)
    ax.set_title('our corner image')
    
    # show opencv corner image
    ax = fig.add_subplot(1, 3, 3)
    plt.imshow(im[:, :, (2, 1, 0)])
    index = np.where(opencv_mask > 0)
    plt.scatter(x=index[1], y=index[0], c='y', s=5)
    ax.set_title('opencv corner image')

    plt.show()
    