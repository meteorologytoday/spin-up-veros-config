In general GMRES performs better when the function `F` is smooth. When `F` is not smooth, then running forward the model can help navigate through it. 

Also, because jvp can be evaluated in two ways: autodiff and finite difference, it would be interesting to see where finite difference can outperform autodiff.
