mydata <- read.csv("serie164R.csv")
View(mydata)
str(mydata)

th <- nrow(mydata) - 5
v <- rep(1, th)

############################
# MAPE - exponentiel modifié
############################

mape_mod <- function(x) (t(abs(mydata[1:th,2] - x[1]*x[2]^mydata[1:th,1] - x[3]) * 100 / mydata[1:th,2]) %*% v) / th

x0_mod <- c(2087.492249,1.043508896,-1181.068886
)
mape_mod(x0_mod)

sol_mod <- optim(x0_mod, mape_mod)
sol_mod
x_mod <- sol_mod$par
mape_mod(x_mod)

############################
# MAPE - Gompertz
############################
mape_gomp <- function(x)
  (t(abs(mydata[1:th,2] - exp(x[1]*x[2]^mydata[1:th,1] + x[3])) * 100 / mydata[1:th,2]) %*% v) / th

x0_gomp <- c(-5.498180945,0.986321595,12.3922553)
mape_gomp(x0_gomp)

sol_gomp <- optim(x0_gomp, mape_gomp)
sol_gomp
x_gomp <- sol_gomp$par
mape_gomp(x_gomp)

############################
# MAPE - Logistique
############################
mape_log <- function(x)
  (t(abs(mydata[1:th,2] - 1/(x[1]*x[2]^mydata[1:th,1] + x[3])) * 100 / mydata[1:th,2]) %*% v) / th

x0_log <- c(0.00092852,0.930971198,-1181.069812)
mape_log(x0_log)

sol_log <- optim(x0_log, mape_log)
sol_log
x_log <- sol_log$par
mape_log(x_log)

############################
# MSE - exponentiel modifié
############################
mse_mod <- function(x)
  (t(mydata[1:th,2] - x[1]*x[2]^mydata[1:th,1] - x[3]) %*%
   (mydata[1:th,2] - x[1]*x[2]^mydata[1:th,1] - x[3])) / th

x0_mod_mse <- c(29.3721198,1.019228402,-12.43400673)
mse_mod(x0_mod_mse)

sol_mod_mse <- optim(x0_mod_mse, mse_mod)
sol_mod_mse
x_mod_mse <- sol_mod_mse$par
mse_mod(x_mod_mse)

############################
# MSE - Gompertz
############################
mse_gomp <- function(x)
  (t(mydata[1:th,2] - exp(x[1]*x[2]^mydata[1:th,1] + x[3])) %*%
   (mydata[1:th,2] - exp(x[1]*x[2]^mydata[1:th,1] + x[3]))) / th

x0_gomp_mse <- c(-5.8499094,0.99498853,8.70691616)
mse_gomp(x0_gomp_mse)

sol_gomp_mse <- optim(x0_gomp_mse, mse_gomp)
sol_gomp_mse
x_gomp_mse <- sol_gomp_mse$par
mse_gomp(x_gomp_mse)

############################
# MSE - Logistique
############################
mse_log <- function(x)
  (t(mydata[1:th,2] - 1/(x[1]*x[2]^mydata[1:th,1] + x[3])) %*%
   (mydata[1:th,2] - 1/(x[1]*x[2]^mydata[1:th,1] + x[3]))) / th

x0_log_mse <- c(0.05315774,0.9710169,0.00340247)
mse_log(x0_log_mse)

sol_log_mse <- optim(x0_log_mse, mse_log)
sol_log_mse
x_log_mse <- sol_log_mse$par
mse_log(x_log_mse)