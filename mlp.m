clear;

t.start = clock;
counter = 0;

%ANN Parameters
numSamp = 40000;
eta = 0.05;
numNeu = 12;

%Initialization
W = rand(numNeu,2);
V = rand(1,numNeu);
sumErr = 0;

%Training
index = [];
MSE = [];
for step = 1:numSamp
    %feedfoward path
    x = [2*rand() - 1; 1];
    actFunc = W * x ;
    decFunc = tanh(actFunc);
    y.hat = V * decFunc;

    %backpropagation
    y.act = 2*x(1)^2 + 1;
    error = y.act - y.hat;
    V = V + eta*error*decFunc';
    W = W + eta * error * V' .* [1 - decFunc] .* [1 + decFunc] * x';

    sumErr = sumErr + 0.5*error^2;
    index(step) = step;
    MSE(step) = sumErr / step;

end

%testing 
count = 0;
for testIn = -2:0.001:2
    count  = count + 1;
    x      = [testIn ; 1];
    actFunc= W * x;
    decFunc= tanh(actFunc);

    out.est(count) = V * decFunc;
    out.act(count) = 2 * testIn^2 + 1;
    inp(count)     = testIn;


end    


subplot(1,2,1)
plot(MSE, 'LineWidth', 1.5)
xlabel('Iteration Step')
ylabel('Mean Squared Error')
title('Training Error')
grid on

subplot(1,2,2)
plot(inp, out.est, 'b', 'LineWidth', 2); hold on
plot(inp, out.act, 'r--', 'LineWidth', 2)
xlabel('Input X')
ylabel('Real and Estimated Output')
legend('Estimated Output', 'Real Output')
title('Model Output Comparison')
grid on
