clc; clear; close all;

%Load data
wineData = readtable('"C:\Users\Aritha Bandara\Desktop\Machine learning and AI\Wine Quality - 3118005\winequality-red.csv"');
X = wineData{:,1:end-1};
y = wineData.quality >= 6;  % Binary label: 1 if quality >= 6

% Stratified 80/20 split
cv = cvpartition(y, 'Holdout', 0.2);
XTrain = X(training(cv), :);
yTrain = y(training(cv), :);
XTest  = X(test(cv), :);
yTest  = y(test(cv), :);

% Normalization
mu = mean(XTrain, 1);
sigma = std(XTrain, 0, 1);
XTrainNorm = (XTrain - mu) ./ sigma;
XTestNorm  = (XTest  - mu) ./ sigma;

fprintf('--- Model Comparison ---\n');

%% 2. apply multiple ML models

models = {'SVM', 'Tree', 'Ensemble', 'kNN'};
bestAcc = 0;

for i = 1:length(models)
    modelName = models{i};
    switch modelName
        case 'SVM'
            Mdl = fitcsvm(XTrainNorm, yTrain, ...
                'KernelFunction','rbf', ...
                'Standardize',false, ...
                'OptimizeHyperparameters','auto', ...
                'HyperparameterOptimizationOptions', struct('ShowPlots',false,'Verbose',0));
        case 'Tree'
            Mdl = fitctree(XTrainNorm, yTrain, ...
                'OptimizeHyperparameters','auto', ...
                'HyperparameterOptimizationOptions', struct('ShowPlots',false,'Verbose',0));
        case 'Ensemble'
            t = templateTree('MaxNumSplits', 10);
            Mdl = fitcensemble(XTrainNorm, yTrain, ...
                'Learners', t, ...
                'OptimizeHyperparameters','auto', ...
                'HyperparameterOptimizationOptions', struct('ShowPlots',false,'Verbose',0));
        case 'kNN'
            Mdl = fitcknn(XTrainNorm, yTrain, ...
                'Standardize', false, ...
                'OptimizeHyperparameters','auto', ...
                'HyperparameterOptimizationOptions', struct('ShowPlots',false,'Verbose',0));
    end

    % Evaluation 
    yPred = predict(Mdl, XTestNorm);
    acc = mean(yPred == yTest);
    fprintf('%s Test Accuracy: %.2f%%\n', modelName, acc * 100);

    if acc > bestAcc
        bestAcc = acc;
        bestModel = modelName;
        bestMdl = Mdl;
    end
end

%% 3. NNmodel

fprintf('\n--- Neural Network ---\n');


YTrainNN = full(ind2vec(yTrain'+1)); % y = 0 or 1 → index 1 or 2


net = patternnet(1); 


net.divideParam.valRatio = 0.0;
net.divideParam.testRatio = 0.0;


net.trainFcn = 'traingd'; 
net.trainParam.lr = 0.1;
net.trainParam.epochs = 100;
net.trainParam.goal = 1e-4;


[net, tr] = train(net, XTrainNorm', YTrainNN);


nnOutputs = net(XTestNorm');
[~, nnPred] = max(nnOutputs); % Returns index 1 or 2
nnPred = nnPred - 1; % Convert back to 0/1
nnAcc = mean(nnPred == yTest');
fprintf('Neural Network Test Accuracy: %.2f%%\n', nnAcc * 100);

%% 4. Final Evaluation

fprintf('\n--- Best Model Summary ---\n');
fprintf('Best Traditional Model: %s with %.2f%% accuracy\n', bestModel, bestAcc * 100);


yPredBest = predict(bestMdl, XTestNorm);
figure;
confusionchart(yTest, yPredBest);
title(sprintf('Confusion Matrix: %s', bestModel));

% ROC Curve
[~, scores] = predict(bestMdl, XTestNorm);
if size(scores, 2) == 2
    [Xroc, Yroc, ~, AUC] = perfcurve(yTest, scores(:,2), 1);
    figure;
    plot(Xroc, Yroc, 'LineWidth', 2);
    title(sprintf('ROC Curve (%s) - AUC = %.2f', bestModel, AUC));
    xlabel('False Positive Rate'); ylabel('True Positive Rate');
end
