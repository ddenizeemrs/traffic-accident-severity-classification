clear; clc; close all;

diary("matlab_tum_ciktilar.txt");

%% EK-1 - VERI OKUMA VE ILK HAZIRLIK

T = readtable("RTA Dataset.csv");

targetName = 'Accident_severity';

numericVars = ["Number_of_vehicles_involved", "Number_of_casualties"];

for j = 1:length(numericVars)

    varName = numericVars(j);

    if ismember(varName, T.Properties.VariableNames)
        if ~isnumeric(T.(varName))
            T.(varName) = str2double(string(T.(varName)));
        end
    end

end

T.(targetName) = categorical(string(T.(targetName)));

T_original = T;

disp("==============================================");
disp("EK-1 - VERI OKUMA VE ILK HAZIRLIK");
disp("==============================================");

disp("Orijinal veri boyutu:");
disp(size(T_original));

disp("Orijinal veri eksik deger sayilari:");
disp(sum(ismissing(T_original)));


%% EK-2 - RASTGELE VERI SILME

disp("==============================================");
disp("EK-2 - RASTGELE VERI SILME");
disp("==============================================");

rng(42);

missingRate = 0.10;

T_missing = T_original;

predictorNames = setdiff(T_original.Properties.VariableNames, targetName);

missingMask = struct();

for i = 1:length(predictorNames)

    varName = predictorNames{i};
    n = height(T_missing);

    missingIndex = rand(n,1) < missingRate;

    missingMask.(varName) = missingIndex;

    if isnumeric(T_missing.(varName))

        T_missing.(varName)(missingIndex) = NaN;

    else

        T_missing.(varName) = string(T_missing.(varName));
        T_missing.(varName)(missingIndex) = missing;

    end

end

disp("Random silme sonrasi eksik deger sayilari:");
disp(sum(ismissing(T_missing)));


%% EK-3 - MEDYAN + MODE IMPUTING

disp("==============================================");
disp("EK-3 - MEDYAN + MODE IMPUTING");
disp("==============================================");

T_imp1 = T_missing;

for i = 1:length(predictorNames)

    varName = predictorNames{i};
    x = T_imp1.(varName);

    if isnumeric(x)

        fillValue = median(x, "omitnan");
        x = fillmissing(x, "constant", fillValue);

    else

        x = categorical(string(x));
        observed = x(~ismissing(x));

        fillValue = mode(observed);
        x = fillmissing(x, "constant", fillValue);

    end

    T_imp1.(varName) = x;

end

disp("Medyan + Mode sonrasi eksik deger sayilari:");
disp(sum(ismissing(T_imp1)));


%% EK-4 - IMPUTING HATA ANALIZI

disp("==============================================");
disp("EK-4 - IMPUTING HATA ANALIZI");
disp("==============================================");

error_imp1 = imputationErrorAnalysis( ...
    T_original, ...
    T_imp1, ...
    missingMask, ...
    targetName, ...
    "Medyan + Mode" ...
);

disp("Imputing Hata Analizi Sonucu:");
disp(error_imp1);

writetable(error_imp1, "imputation_error_median_mode.csv");
writetable(T_missing, "RTA_missing_random.csv");
writetable(T_imp1, "RTA_imputed_median_mode.csv");


%% EK-5 - VERI DENGESIZLIGI ANALIZI

disp("==============================================");
disp("EK-5 - VERI DENGESIZLIGI ANALIZI");
disp("==============================================");

T_balance = T_imp1;

T_balance.(targetName) = categorical(string(T_balance.(targetName)));

classCounts = countcats(T_balance.(targetName));
classNames = categories(T_balance.(targetName));

classPercent = 100 * classCounts / sum(classCounts);

imbalanceRatio = max(classCounts) / min(classCounts);

classDistributionTable = table( ...
    string(classNames), ...
    classCounts, ...
    classPercent, ...
    'VariableNames', {'Sinif', 'GozlemSayisi', 'Yuzde'} ...
);

disp("Sinif Dagilimi:");
disp(classDistributionTable);

fprintf("\nDengesizlik Orani max/min: %.4f\n", imbalanceRatio);

figure('Name', 'Veri Dengesizligi Analizi', 'Color', 'w');

bar(classCounts);

set(gca, 'XTick', 1:length(classNames), 'XTickLabel', classNames);

xlabel('Accident Severity Siniflari');
ylabel('Gozlem Sayisi');
title('Accident severity Sinif Dagilimi');

grid on;

for i = 1:length(classCounts)
    text(i, classCounts(i), sprintf('%.2f%%', classPercent(i)), ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', ...
        'FontSize', 10);
end

saveas(gcf, "class_distribution_accident_severity.png");

writetable(classDistributionTable, "class_distribution_table.csv");


%% EK-6 - FEATURE IMPORTANCE ANALIZI

disp("==============================================");
disp("EK-6 - FEATURE IMPORTANCE ANALIZI");
disp("==============================================");

T_fi = T_imp1;

T_fi.(targetName) = categorical(string(T_fi.(targetName)));

if ismember("Time", T_fi.Properties.VariableNames)

    timeStr = string(T_fi.Time);
    hourVals = str2double(extractBefore(timeStr, ":"));

    if all(isnan(hourVals))
        hourVals = str2double(timeStr);
    end

    if any(isnan(hourVals))
        hourVals = fillmissing(hourVals, "constant", median(hourVals, "omitnan"));
    end

    T_fi.Time = hourVals;

end

numericVarsFI = ["Time", "Number_of_vehicles_involved", "Number_of_casualties"];

predictorNamesFI = setdiff(T_fi.Properties.VariableNames, targetName);

for i = 1:length(predictorNamesFI)

    varName = predictorNamesFI{i};

    if ~ismember(varName, numericVarsFI)
        T_fi.(varName) = categorical(string(T_fi.(varName)));
    end

end

cvFI = cvpartition(T_fi.(targetName), 'HoldOut', 0.20);

T_train_FI = T_fi(training(cvFI), :);

treeTemplate = templateTree('MaxNumSplits', 20);

MdlFI = fitcensemble( ...
    T_train_FI, ...
    targetName, ...
    'Method', 'Bag', ...
    'NumLearningCycles', 100, ...
    'Learners', treeTemplate ...
);

importanceScores = predictorImportance(MdlFI);

[sortedScores, idx] = sort(importanceScores, 'descend');

sortedNames = predictorNamesFI(idx);

if sum(sortedScores) > 0
    sortedPercent = 100 * sortedScores / sum(sortedScores);
else
    sortedPercent = sortedScores;
end

topN_FI = min(15, length(sortedNames));

figure('Name', 'Feature Importance', 'Color', 'w');

barh(sortedPercent(1:topN_FI));

set(gca, 'YTick', 1:topN_FI, 'YTickLabel', sortedNames(1:topN_FI));
set(gca, 'YDir', 'reverse');

xlabel('Onem Skoru (%)');
ylabel('Degiskenler');
title('Accident severity Icin Degisken Onem Skorlari');

grid on;

saveas(gcf, "feature_importance_median_mode.png");

featureImportanceTable = table( ...
    string(sortedNames(:)), ...
    sortedScores(:), ...
    sortedPercent(:), ...
    'VariableNames', {'Degisken', 'OnemSkoru', 'OnemYuzdesi'} ...
);

disp("Feature Importance Sonuclari:");
disp(featureImportanceTable);

writetable(featureImportanceTable, "feature_importance_median_mode.csv");


%% EK-7 - EGITIM-TEST AYRIMI VE ONE-HOT ENCODING

disp("==============================================");
disp("EK-7 - EGITIM-TEST AYRIMI VE ONE-HOT ENCODING");
disp("==============================================");

T_model = T_imp1;

Y = categorical(string(T_model.(targetName)));

if ismember("Time", T_model.Properties.VariableNames)

    timeStr = string(T_model.Time);
    hourVals = str2double(extractBefore(timeStr, ":"));

    if all(isnan(hourVals))
        hourVals = str2double(timeStr);
    end

    if any(isnan(hourVals))
        hourVals = fillmissing(hourVals, "constant", median(hourVals, "omitnan"));
    end

    T_model.Time = hourVals;

end

predictorNames = setdiff(T_model.Properties.VariableNames, targetName);

T_predictors = T_model(:, predictorNames);

X = [];
encodedFeatureNames = strings(0);

for i = 1:length(predictorNames)

    varName = predictorNames{i};
    x = T_predictors.(varName);

    if isnumeric(x)

        X = [X, double(x)];
        encodedFeatureNames(end+1) = string(varName);

    else

        xCat = categorical(string(x));
        D = dummyvar(xCat);
        cats = categories(xCat);

        X = [X, D];

        for j = 1:length(cats)
            encodedFeatureNames(end+1) = string(varName) + "_" + string(cats{j});
        end

    end

end

X(isnan(X)) = 0;
X(isinf(X)) = 0;

rng(42);

cv = cvpartition(Y, 'HoldOut', 0.20);

X_train = X(training(cv), :);
Y_train = Y(training(cv));

X_test = X(test(cv), :);
Y_test = Y(test(cv));

fprintf("Egitim veri sayisi: %d\n", length(Y_train));
fprintf("Test veri sayisi: %d\n", length(Y_test));


%% EK-8 - UC MAKINE OGRENMESI MODELI

disp("==============================================");
disp("EK-8 - UC MAKINE OGRENMESI MODELI");
disp("==============================================");

Mdl_tree = fitctree(X_train, Y_train);

Y_train_tree = predict(Mdl_tree, X_train);
Y_test_tree = predict(Mdl_tree, X_test);

metrics_train_tree = classificationMetricsLocal(Y_train, Y_train_tree, "Karar Agaci", "Egitim");
metrics_test_tree = classificationMetricsLocal(Y_test, Y_test_tree, "Karar Agaci", "Test");


Mdl_knn = fitcknn(X_train, Y_train, ...
    'NumNeighbors', 5, ...
    'Standardize', true);

Y_train_knn = predict(Mdl_knn, X_train);
Y_test_knn = predict(Mdl_knn, X_test);

metrics_train_knn = classificationMetricsLocal(Y_train, Y_train_knn, "KNN", "Egitim");
metrics_test_knn = classificationMetricsLocal(Y_test, Y_test_knn, "KNN", "Test");


svmTemplate = templateSVM( ...
    'KernelFunction', 'linear', ...
    'Standardize', true);

Mdl_svm = fitcecoc(X_train, Y_train, ...
    'Learners', svmTemplate, ...
    'Coding', 'onevsall');

Y_train_svm = predict(Mdl_svm, X_train);
Y_test_svm = predict(Mdl_svm, X_test);

metrics_train_svm = classificationMetricsLocal(Y_train, Y_train_svm, "SVM", "Egitim");
metrics_test_svm = classificationMetricsLocal(Y_test, Y_test_svm, "SVM", "Test");


%% EK-9 - MODEL PERFORMANS METRIKLERI VE CONFUSION MATRIX

disp("==============================================");
disp("EK-9 - MODEL PERFORMANS METRIKLERI VE CONFUSION MATRIX");
disp("==============================================");

allMetrics = [
    metrics_train_tree;
    metrics_test_tree;
    metrics_train_knn;
    metrics_test_knn;
    metrics_train_svm;
    metrics_test_svm
];

disp("Model Performans Metrikleri:");
disp(allMetrics);

writetable(allMetrics, "model_performance_metrics.csv");

figure('Name', 'Karar Agaci Confusion Matrix', 'Color', 'w');
confusionchart(Y_test, Y_test_tree);
title('Karar Agaci - Test Confusion Matrix');
saveas(gcf, "confusion_tree_test.png");

figure('Name', 'KNN Confusion Matrix', 'Color', 'w');
confusionchart(Y_test, Y_test_knn);
title('KNN - Test Confusion Matrix');
saveas(gcf, "confusion_knn_test.png");

figure('Name', 'SVM Confusion Matrix', 'Color', 'w');
confusionchart(Y_test, Y_test_svm);
title('SVM - Test Confusion Matrix');
saveas(gcf, "confusion_svm_test.png");


%% EK-10 - LIME/SHAP BENZERI DEGISKEN ONEM ANALIZI

disp("==============================================");
disp("EK-10 - LIME/SHAP BENZERI DEGISKEN ONEM ANALIZI");
disp("==============================================");

encodedOriginalNames = strings(length(encodedFeatureNames), 1);

predictorNamesStr = string(predictorNames);

[~, sortIdx] = sort(strlength(predictorNamesStr), "descend");

predictorNamesSorted = predictorNamesStr(sortIdx);

for j = 1:length(encodedFeatureNames)

    encodedName = string(encodedFeatureNames(j));
    matched = false;

    for k = 1:length(predictorNamesSorted)

        originalName = predictorNamesSorted(k);

        if encodedName == originalName || startsWith(encodedName, originalName + "_")
            encodedOriginalNames(j) = originalName;
            matched = true;
            break;
        end

    end

    if ~matched
        encodedOriginalNames(j) = encodedName;
    end

end

originalFeatureNames = unique(encodedOriginalNames, "stable");

numRepeats = 5;
topN = 10;
commonTopN = 10;

importance_tree = permutationImportanceGrouped( ...
    Mdl_tree, X_test, Y_test, encodedOriginalNames, originalFeatureNames, numRepeats);

importance_knn = permutationImportanceGrouped( ...
    Mdl_knn, X_test, Y_test, encodedOriginalNames, originalFeatureNames, numRepeats);

importance_svm = permutationImportanceGrouped( ...
    Mdl_svm, X_test, Y_test, encodedOriginalNames, originalFeatureNames, numRepeats);

table_tree = createImportanceTable(originalFeatureNames, importance_tree, "Karar Agaci");
table_knn = createImportanceTable(originalFeatureNames, importance_knn, "KNN");
table_svm = createImportanceTable(originalFeatureNames, importance_svm, "SVM");

disp("Karar Agaci Degisken Onem Tablosu:");
disp(table_tree);

disp("KNN Degisken Onem Tablosu:");
disp(table_knn);

disp("SVM Degisken Onem Tablosu:");
disp(table_svm);


%% EK-11 - ORTAK DEGISKEN ANALIZI VE GRAFIKLER

disp("==============================================");
disp("EK-11 - ORTAK DEGISKEN ANALIZI VE GRAFIKLER");
disp("==============================================");

top_tree = table_tree.Degisken(1:min(commonTopN, height(table_tree)));
top_knn = table_knn.Degisken(1:min(commonTopN, height(table_knn)));
top_svm = table_svm.Degisken(1:min(commonTopN, height(table_svm)));

commonFeatures = intersect(intersect(top_tree, top_knn), top_svm);

commonFeatureTable = table(commonFeatures, ...
    'VariableNames', {'Uc_Modelde_Ortak_Onemli_Degisken'});

disp("Uc modelde ortak cikan onemli degiskenler:");
disp(commonFeatureTable);

writetable(table_tree, "importance_tree.csv");
writetable(table_knn, "importance_knn.csv");
writetable(table_svm, "importance_svm.csv");
writetable(commonFeatureTable, "common_important_features.csv");

figure('Name', 'Model Bazli Degisken Onemleri', 'Color', 'w');

tiledlayout(1,3);

nexttile;
barh(table_tree.OnemYuzdesi(1:topN));
set(gca, 'YTick', 1:topN, 'YTickLabel', table_tree.Degisken(1:topN));
set(gca, 'YDir', 'reverse');
xlabel('Onem Yuzdesi (%)');
title('Karar Agaci');
grid on;

nexttile;
barh(table_knn.OnemYuzdesi(1:topN));
set(gca, 'YTick', 1:topN, 'YTickLabel', table_knn.Degisken(1:topN));
set(gca, 'YDir', 'reverse');
xlabel('Onem Yuzdesi (%)');
title('KNN');
grid on;

nexttile;
barh(table_svm.OnemYuzdesi(1:topN));
set(gca, 'YTick', 1:topN, 'YTickLabel', table_svm.Degisken(1:topN));
set(gca, 'YDir', 'reverse');
xlabel('Onem Yuzdesi (%)');
title('SVM');
grid on;

sgtitle('Uc Model Icin Degisken Onem Skorlari');

saveas(gcf, "model_bazli_degisken_onemleri.png");


figure('Name', 'Ortak Onemli Degiskenler', 'Color', 'w');

if isempty(commonFeatures)

    text(0.1, 0.5, 'Ilk 10 degisken icinde uc modelde ortak degisken bulunmamistir.', ...
        'FontSize', 12);

    axis off;

else

    commonScores = zeros(length(commonFeatures), 3);

    for i = 1:length(commonFeatures)

        f = commonFeatures(i);

        idxTree = table_tree.Degisken == f;
        idxKnn = table_knn.Degisken == f;
        idxSvm = table_svm.Degisken == f;

        commonScores(i,1) = table_tree.OnemYuzdesi(idxTree);
        commonScores(i,2) = table_knn.OnemYuzdesi(idxKnn);
        commonScores(i,3) = table_svm.OnemYuzdesi(idxSvm);

    end

    bar(commonScores);

    set(gca, 'XTick', 1:length(commonFeatures), 'XTickLabel', commonFeatures);

    xlabel('Ortak Degiskenler');
    ylabel('Onem Yuzdesi (%)');

    legend({'Karar Agaci', 'KNN', 'SVM'}, 'Location', 'best');

    title('Uc Modelde Ortak Olan Onemli Degiskenler');

    grid on;

end

saveas(gcf, "ortak_onemli_degiskenler.png");

disp("==============================================");
disp("TUM ISLEMLER TAMAMLANDI.");
disp("CSV, PNG ve TXT cikti dosyalari kaydedildi.");
disp("==============================================");

diary off;


%% FONKSIYONLAR


function result = imputationErrorAnalysis(T_original, T_imputed, missingMask, targetName, methodName)

    predictorNames = setdiff(T_original.Properties.VariableNames, targetName);

    totalCat = 0;
    correctCat = 0;
    numericErrors = [];

    for i = 1:length(predictorNames)

        varName = predictorNames{i};

        if ~isfield(missingMask, varName)
            continue;
        end

        idx = missingMask.(varName);

        if sum(idx) == 0
            continue;
        end

        originalValues = T_original.(varName)(idx);
        imputedValues = T_imputed.(varName)(idx);

        if isnumeric(T_original.(varName))

            originalValues = double(originalValues);
            imputedValues = double(imputedValues);

            validIdx = ~isnan(originalValues) & ~isnan(imputedValues);

            originalValues = originalValues(validIdx);
            imputedValues = imputedValues(validIdx);

            errors = originalValues - imputedValues;
            numericErrors = [numericErrors; errors];

        else

            originalValues = string(originalValues);
            imputedValues = string(imputedValues);

            validIdx = ~ismissing(originalValues) & ~ismissing(imputedValues);

            originalValues = originalValues(validIdx);
            imputedValues = imputedValues(validIdx);

            totalCat = totalCat + numel(originalValues);
            correctCat = correctCat + sum(originalValues == imputedValues);

        end

    end

    if isempty(numericErrors)

        MAE = NaN;
        MSE = NaN;
        RMSE = NaN;

    else

        MAE = mean(abs(numericErrors));
        MSE = mean(numericErrors.^2);
        RMSE = sqrt(MSE);

    end

    if totalCat == 0
        CatAccuracy = NaN;
    else
        CatAccuracy = correctCat / totalCat;
    end

    result = table( ...
        string(methodName), ...
        MAE, ...
        MSE, ...
        RMSE, ...
        CatAccuracy, ...
        totalCat, ...
        correctCat, ...
        'VariableNames', {'ImputingYontemi', 'Numeric_MAE', 'Numeric_MSE', 'Numeric_RMSE', ...
                          'Categorical_Accuracy', 'Toplam_Kategorik_Silinen', 'Dogru_Doldurulan'} ...
    );

end


function result = classificationMetricsLocal(Y_true, Y_pred, modelName, dataType)

    Y_true = categorical(Y_true);
    Y_pred = categorical(Y_pred);

    classes = categories(Y_true);

    C = confusionmat(Y_true, Y_pred, 'Order', classes);

    accuracy = sum(diag(C)) / sum(C(:));

    precisionList = zeros(length(classes),1);
    recallList = zeros(length(classes),1);
    f1List = zeros(length(classes),1);
    specificityList = zeros(length(classes),1);
    gscoreList = zeros(length(classes),1);

    for i = 1:length(classes)

        TP = C(i,i);
        FN = sum(C(i,:)) - TP;
        FP = sum(C(:,i)) - TP;
        TN = sum(C(:)) - TP - FN - FP;

        precision = TP / (TP + FP);
        recall = TP / (TP + FN);
        sensitivity = recall;
        specificity = TN / (TN + FP);

        f1 = 2 * (precision * recall) / (precision + recall);
        gscore = sqrt(sensitivity * specificity);

        if isnan(precision), precision = 0; end
        if isnan(recall), recall = 0; end
        if isnan(sensitivity), sensitivity = 0; end
        if isnan(specificity), specificity = 0; end
        if isnan(f1), f1 = 0; end
        if isnan(gscore), gscore = 0; end

        precisionList(i) = precision;
        recallList(i) = recall;
        f1List(i) = f1;
        specificityList(i) = specificity;
        gscoreList(i) = gscore;

    end

    macroPrecision = mean(precisionList);
    macroRecall = mean(recallList);
    macroSensitivity = macroRecall;
    macroF1 = mean(f1List);
    macroGScore = mean(gscoreList);

    Y_true_str = string(Y_true);
    Y_pred_str = string(Y_pred);
    class_str = string(classes);

    Y_true_num = zeros(length(Y_true_str),1);
    Y_pred_num = zeros(length(Y_pred_str),1);

    for i = 1:length(class_str)
        Y_true_num(Y_true_str == class_str(i)) = i;
        Y_pred_num(Y_pred_str == class_str(i)) = i;
    end

    mseValue = mean((Y_true_num - Y_pred_num).^2);

    Y_pred_cat = categorical(Y_pred, classes);
    predCounts = countcats(Y_pred_cat);
    predProb = predCounts / sum(predCounts);
    predProb(predProb == 0) = [];

    entropyValue = -sum(predProb .* log2(predProb));

    result = table( ...
        string(modelName), ...
        string(dataType), ...
        accuracy, ...
        macroPrecision, ...
        macroRecall, ...
        macroSensitivity, ...
        macroF1, ...
        macroGScore, ...
        mseValue, ...
        entropyValue, ...
        'VariableNames', {'Model', 'VeriTipi', 'Accuracy', 'Precision', 'Recall', ...
                          'Sensitivity', 'F_Measure', 'G_Score', 'MSE', 'Entropy'} ...
    );

end


function importanceScores = permutationImportanceGrouped(Mdl, X_test, Y_test, encodedOriginalNames, originalFeatureNames, numRepeats)

    Y_pred_base = predict(Mdl, X_test);

    baselineF1 = macroF1Score(Y_test, Y_pred_base);

    importanceScores = zeros(length(originalFeatureNames), 1);

    for i = 1:length(originalFeatureNames)

        featureName = originalFeatureNames(i);

        cols = find(encodedOriginalNames == featureName);

        f1Drops = zeros(numRepeats, 1);

        for r = 1:numRepeats

            X_perm = X_test;

            randomOrder = randperm(size(X_perm, 1));

            X_perm(:, cols) = X_perm(randomOrder, cols);

            Y_pred_perm = predict(Mdl, X_perm);

            permF1 = macroF1Score(Y_test, Y_pred_perm);

            f1Drops(r) = baselineF1 - permF1;

        end

        importanceScores(i) = max(mean(f1Drops), 0);

    end

end


function tbl = createImportanceTable(featureNames, scores, modelName)

    if sum(scores) > 0
        percentScores = 100 * scores / sum(scores);
    else
        percentScores = zeros(size(scores));
    end

    [sortedScores, idx] = sort(scores, 'descend');

    sortedNames = featureNames(idx);
    sortedPercent = percentScores(idx);

    tbl = table( ...
        repmat(string(modelName), length(sortedNames), 1), ...
        sortedNames(:), ...
        sortedScores(:), ...
        sortedPercent(:), ...
        'VariableNames', {'Model', 'Degisken', 'OnemSkoru', 'OnemYuzdesi'} ...
    );

end


function f1 = macroF1Score(Y_true, Y_pred)

    Y_true = categorical(Y_true);
    Y_pred = categorical(Y_pred);

    classes = categories(Y_true);

    C = confusionmat(Y_true, Y_pred, 'Order', classes);

    f1List = zeros(length(classes), 1);

    for i = 1:length(classes)

        TP = C(i,i);
        FN = sum(C(i,:)) - TP;
        FP = sum(C(:,i)) - TP;

        precision = TP / (TP + FP);
        recall = TP / (TP + FN);

        f1Class = 2 * (precision * recall) / (precision + recall);

        if isnan(f1Class)
            f1Class = 0;
        end

        f1List(i) = f1Class;

    end

    f1 = mean(f1List);

end