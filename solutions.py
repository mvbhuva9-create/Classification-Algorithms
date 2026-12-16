from __future__ import annotations
import numpy as np
from inputs import *
from support import safeguarded_newton_update
from sklearn.tree import DecisionTreeClassifier
import math
def confusion_matrix(y_true, y_pred, classes) -> np.ndarray:
    matrix=[]
    C=len(classes)
    for i in range(C):
        row=[]
        for j in range(C):
            row.append(np.sum((y_true==classes[i]) & (y_pred==classes[j])))
        matrix.append(row)
    return np.array(matrix,dtype=int)

def binary_metrics(y_true,y_pred) -> dict[str, float]:
    TP=np.sum((y_true==1) & (y_pred==1))
    FP=np.sum((y_true==0) & (y_pred==1))
    FN=np.sum((y_true==1) & (y_pred==0))
    TN=np.sum((y_true==0) & (y_pred==0))
    return {
        "accuracy": (TP + TN)/(TP + TN + FP + FN) if (TP+TN+FP+FN)!=0 else 0.0,
        "precision" : TP/(TP + FP) if (TP+FP)!=0 else 0.0,
        "recall" : TP/(TP+FN) if (TP+FN)!=0 else 0.0,
        "f1": 2*TP/(2*TP + FP + FN) if (TP+FP+FN)!=0 else 0.0
    }

def standardize_train_apply(X_train,X_other) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean=np.mean(X_train,axis=0)
    std=np.std(X_train,axis=0)
    std=np.where(std==0,1.0,std)
    X_train_std=(X_train-mean)/std
    X_other_std=(X_other - mean)/std
    return (X_train_std,X_other_std,mean,std)

def knn_posterior(x,X_train,y_train,K,classes) -> np.ndarray:
    dist=np.linalg.norm(X_train-x,axis=1)
    closest=np.argsort(dist)
    frac=np.zeros(len(classes))
    for i in range(K):
        clas=y_train[closest[i]]
        posn=-1
        for j in range(len(classes)):
            if clas==classes[j]:
                posn=j
                break
        frac[posn]+=1
    frac=frac/np.sum(frac)
    return np.array(frac)
    
def bayes_and_one_nn_error(p) -> tuple[np.ndarray, np.ndarray]:
    bayes_error=np.where(p<1-p,p,1-p)
    one_nn_error=2*p*(1-p)
    return np.array(bayes_error,dtype=float), np.array(one_nn_error,dtype=float)    
    

def gaussian_log_likelihood(x,mean,var) -> float:
    var=np.clip(var,1e-9,np.inf)
    J=0
    for j in range(len(x)):
        J+=(-1/2)*np.log(2*np.pi*var[j]) -1/2*(x[j]-mean[j])**2/var[j]
    return float(J)

def gaussian_nb_parameters(X,y) -> dict[str, np.ndarray]:
    classes=np.unique(y)
    prior=[]
    mean=[]
    var=[]
    for j in range(len(classes)):
        clas=classes[j]
        prior.append(np.sum(y==clas))
        mean.append(np.mean(X[y==clas],axis=0))
        var.append(np.maximum(np.var(X[y==clas],axis=0),1e-9))
    mean=np.array(mean,dtype=float)
    var=np.array(var,dtype=float)
    prior=np.array(prior,dtype=float)
    prior=prior/np.sum(prior)
    return {
        "classes":classes,
        "prior":prior,
        "mean":mean,
        "var":var
    }

def bernoulli_nb_parameters(X,y,alpha=1.) -> dict[str, np.ndarray]:
    classes=np.unique(y)
    prior=[]
    prob=[]
    for j in range(len(classes)):
        clas=classes[j]
        prior.append(np.sum(y==clas))
        ele=X[y==clas]
        prob.append((np.sum(ele,axis=0)+alpha)/(np.shape(ele)[0]+2*alpha) )
    prior=np.array(prior,dtype=float)
    prior=prior/np.sum(prior)
    return {
        "classes":classes,
        "prior":prior,
        "prob":np.array(prob,dtype=float)
    }


def stable_sigmoid(z) -> np.ndarray:
    z=np.asarray(z,dtype=float)
    pos_mask=z>0
    new=np.zeros(np.shape(z))
    new[pos_mask]=1/(1+np.exp(-1*z[pos_mask]))
    new[~pos_mask]=np.exp(z[~pos_mask])/(1+np.exp(z[~pos_mask]))
    return new

def binary_cross_entropy(y,p) -> float:
    N=len(y)
    J=0
    for i in range(N):
        J+=y[i]*np.log(np.maximum(1e-12,p[i])) + (1-y[i])*np.log(np.maximum(1e-12,1-p[i]))
    return float(float(-J)/N)

def logistic_gradient(X,y,w,l2=0.) -> np.ndarray:
    p=stable_sigmoid(X@w)
    N=len(X)
    t1= X.T @ (p-y) / N
    w=w.copy()
    w[0]=0
    return t1+l2*w

def logistic_hessian(X,w,l2=0.) -> np.ndarray:
    p=stable_sigmoid(X@w)
    
    D=np.zeros((len(p),len(p)))
    D[np.arange(len(p)),np.arange(len(p))]=p*(1-p)
    D2=np.zeros((len(w),len(w)))
    D2[np.arange(len(w)),np.arange(len(w))]=1
    N=len(p)
    D2[0,0]=0
    return X.T@D@X/N + l2*D2

def softmax_loss_probabilities(X,W,t) -> tuple[float, np.ndarray]:
    S=X@W
    S=S-np.max(S,axis=1,keepdims=True)
    S2=np.exp(S)
    S_prob=S2/np.sum(S2,axis=1,keepdims=True)
    S_sum=np.sum(S2,axis=1)
    L=0
    for i in range(len(t)):
        L+=-S[i][t[i]] + np.log(S_sum[i])
    L=L/len(t)
    return L,S_prob
        
    

def svm_primal_objective(X,y_pm1,w,b,C) -> tuple[float, float]:
    hn=np.maximum(0,1-y_pm1*(X@w+b))
    return np.sum(hn), (np.linalg.norm(w)**2)/2 + C*np.sum(hn)

def rbf_kernel(X,Z,gamma) -> np.ndarray:
    return np.exp(-1*gamma*np.linalg.norm(X[:,None,:]-Z[None,:,:],axis=2)**2)

def node_impurities(class_counts) -> tuple[float, float]:
    if len(class_counts)==0 or np.sum(class_counts)==0:
        return 0.0,0.0
    p=class_counts/np.sum(class_counts)
    gini=1-np.sum(p*p)
    entropy=-1*np.sum(p*np.where(p==0,0,np.log2(p)))
    return gini,entropy

def best_gini_split(X,y) -> tuple[int | None, float | None, float]:
    eps=1e-12
    N=len(X)
    gain=0
    feature=None
    threshold=None
    classes,class_counts=np.unique(y,return_counts=True)
    if np.sum(class_counts)!=0:
        p=class_counts/np.sum(class_counts)
        parent_gini=1-np.sum(p*p)
    else:
        return None, None, 0.0
    for i in range(X.shape[1]):
        vals=X[:,i]
        sorted_vals=np.unique(vals)
        for j in range(len(sorted_vals)-1):
            thresh=(sorted_vals[j]+sorted_vals[j+1])/2
            child1=vals<=thresh
            child2=vals>thresh
            y_child1=y[child1]
            y_child2=y[child2]
            c1,cc1=np.unique(y_child1,return_counts=True)
            c2,cc2=np.unique(y_child2,return_counts=True)
            p1=cc1/np.sum(cc1)
            p2=cc2/np.sum(cc2)
            child1_gini=1-np.sum(p1*p1)
            child2_gini=1-np.sum(p2*p2)
            new_gini=(np.sum(child1)*child1_gini + np.sum(child2)*child2_gini)/ N
            if parent_gini-new_gini>gain+eps:
                gain=parent_gini-new_gini
                threshold=thresh
                feature=i
    return feature,threshold,gain

def bootstrap_oob(n_samples,seed=42) -> tuple[np.ndarray, np.ndarray]:
    N=n_samples
    rng=np.random.default_rng(seed)
    batch=rng.integers(0,N,N)
    oob=[]
    for i in range(N):
        if i not in batch:
            oob.append(i)
    return np.array(batch,dtype=int), np.array(oob,dtype=int)

def majority_vote(predictions,classes) -> np.ndarray:
    vote=[]
    for i in range(np.shape(predictions)[1]):
        column=predictions[:,i]
        cs,counts=np.unique(column,return_counts=True)
        vote.append(cs[np.argmax(counts)])
    return np.array(vote)

def select_f1_threshold(y_validation,p_validation,thresholds) -> tuple[float, np.ndarray]:
    f1_scores=[]
    for i in range(len(thresholds)):
        threshold=thresholds[i]
        y_pred=p_validation>=threshold
        f1_scores.append(binary_metrics(y_validation,y_pred)["f1"])
    
    f1_scores=np.array(f1_scores)
    return thresholds[np.argmax(f1_scores)],f1_scores

def knn_model_selection(X_train,y_train,X_validation,y_validation,k_values) -> tuple[int, np.ndarray]:
    # X_train,X_validation,m,s=standardize_train_apply(X_train,X_validation)
    accuracies=[]
    classes=np.unique(y_train)
    for k in k_values:
        accuracy=0
        for i in range(len(X_validation)):
            # i need the k closest elements
            x=X_validation[i]
            c=classes[np.argmax(knn_posterior(x,X_train,y_train,k,classes))]
            if c==y_validation[i]:
                accuracy+=1
        accuracies.append(accuracy)
    accuracies=np.array(accuracies)
    return k_values[np.argmax(accuracies)],accuracies/len(X_validation)

def naive_bayes_predict(X_train,y_train,X_query,kind='gaussian',alpha=1.) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    classes=np.unique(y_train)
    priors=[]
    for c in classes:
        priors.append(np.sum(y_train==c))
    priors=np.array(priors)
    priors=priors/len(y_train)
    log_priors=np.log(priors)
    if kind == 'gaussian':
        means=[]
        var=[]
        for c in classes:
            X_c=X_train[y_train==c]
            means.append(np.mean(X_c,axis=0))
            var.append(np.clip(np.var(X_c,axis=0),1e-12,np.inf))
        means=np.array(means)
        var=np.array(var)
        matrix=[]
        for q in X_query:
            row=[]
            for i in range(len(classes)):
                row.append(gaussian_log_likelihood(q,means[i],var[i]))
            matrix.append(row)
        matrix=np.array(matrix)
    elif kind == "bernoulli":
        p=bernoulli_nb_parameters(X_train,y_train,alpha)["prob"]
        matrix=[]
        for q in X_query:
            row=[]
            for i in range(len(classes)):
                prob=np.sum(q*np.log(np.clip(p[i],1e-12,np.inf))+(1-q)*np.log(np.clip(1-p[i],1e-12,np.inf)))
                row.append(prob)
            matrix.append(row)
        matrix=np.array(matrix)
            
    else:
        raise NotImplementedError
    posteriors=log_priors[None,:]+matrix
    posteriors=posteriors-np.max(posteriors,axis=1,keepdims=True)
    posteriors=np.exp(posteriors)
    posteriors=posteriors/np.sum(posteriors,axis=1,keepdims=True)
    predictions=classes[np.argmax(posteriors,axis=1)]
    return predictions,posteriors,classes

def logistic_gradient_descent(X,y,learning_rate=0.1,max_steps=500,tol=1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Task 23 (required): batch gradient descent on mean binary cross-entropy."""
    loss=[]
    w=np.zeros(np.shape(X)[1])
    z=X@w
    l=np.sum(np.log(1+np.exp(z))-y*z)/len(y)
    loss.append(l)
    for i in range(max_steps):
        g=logistic_gradient(X,y,w)
        if np.linalg.norm(g)<=tol:
            break
        w=w-learning_rate*g
        z=X@w
        l=np.sum(np.logaddexp(0,z)-y*z)/len(y)
        loss.append(l)
    return np.array(w),np.array(loss)

def decision_tree_train_predict(X_train,y_train,X_query,max_depth=4,min_samples_split=2) -> tuple[dict[str, object], np.ndarray]:
    def tree_creator(X_tree,y_tree,depth):
        classes=np.unique(y_tree)
        counts=[]
        for c in classes:
            counts.append(np.sum(y_tree==c))
        counts=np.array(counts)
        if depth==max_depth or len(X_tree)<min_samples_split:
            return {
                "prediction":classes[np.argmax(counts)]
            }
        f,t,g=best_gini_split(X_tree,y_tree)
        if g==0:
            return{
                "prediction":classes[np.argmax(counts)]
            }
        left_mask=X_tree[:,f]<=t
        X_left=X_tree[left_mask]
        X_right=X_tree[~left_mask]
        y_left=y_tree[left_mask]
        y_right=y_tree[~left_mask]
        return {
            "feature":f,
            "threshold":t,
            "left":tree_creator(X_left,y_left,depth+1),
            "right":tree_creator(X_right,y_right,depth+1),
            "prediction":classes[np.argmax(counts)]
        }
    tree=tree_creator(X_train,y_train,0)
    predictions=[]
    for q in X_query:
        def traverse(q,node):
            if "feature" not in node:
                return node["prediction"]
            f=node["feature"]
            t=node["threshold"]
            if q[f]<=t:
                return traverse(q,node["left"])
            else:
                return traverse(q,node["right"])
        predictions.append(traverse(q,tree))
    return tree,np.array(predictions)
    

def forest_oob(X,y,X_query,n_estimators=30,max_depth=None,max_features=None,seed=42) -> dict[str, object]:
    if max_features==None:
        max_features=max(1,math.floor(int(np.shape(X)[1])**0.5))
    N=len(X)
    rng=np.random.default_rng(seed)
    oob_predictions=[]
    oob_counts=np.zeros(N)
    predictions=[]
    classes=np.unique(y)
    for i in range(n_estimators):
        bootstrap_seed=rng.integers((2**31)-1)
        tree_seed=rng.integers((2**31)-1)
        batch,oob=bootstrap_oob(N,bootstrap_seed)
        X_boot=X[batch]
        y_boot=y[batch]
        clf = DecisionTreeClassifier(max_depth=max_depth, max_features=max_features, random_state=tree_seed)
        clf.fit(X_boot, y_boot)
        if len(oob)!=0:
            X_oob=X[oob]
            oob_preds= clf.predict(X_oob)
            oob_preds_row=np.full(N,-1)
            oob_preds_row[oob]=oob_preds
            oob_predictions.append(oob_preds_row)
            oob_counts[oob]=oob_counts[oob]+1
        else:
            oob_preds_row=np.full(N,-1)
            oob_predictions.append(oob_preds_row)
        predictions.append(clf.predict(X_query))
    oob_predictions=np.array(oob_predictions)
    predictions=np.array(predictions)
    oob_p=[]
    for i in range(N):
        pred=oob_predictions[:,i]
        if np.all(pred==-1):
            oob_p.append(-1)
            continue
        pred=pred[pred!=-1]
        counts=[]
        for c in classes:
            counts.append(np.sum(pred==c))
        counts=np.array(counts)
        oob_p.append(classes[np.argmax(counts)])
    p=[]
    for i in range(len(X_query)):
        pred=predictions[:,i]
        counts=[]
        for c in classes:
            counts.append(np.sum(pred==c))
        counts=np.array(counts)
        p.append(classes[np.argmax(counts)])
    p=np.array(p)
    oob_p=np.array(oob_p)
    oob_coverage=np.sum(oob_counts>0)/N
    covered=oob_p[oob_p!=-1]
    if len(covered)==0:
        oob_accuracy=float('nan')
    else:
        oob_accuracy= np.sum(covered==y[oob_p!=-1])/len(covered)
    d={
        "predictions":p,
        "oob_predictions":oob_p,
        "oob_counts":np.array(oob_counts,dtype=int),
        "oob_accuracy":oob_accuracy,
        "oob_coverage":oob_coverage
    }
    return d
        