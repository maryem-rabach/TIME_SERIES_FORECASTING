library(prophet)

th <- nrow(mydata) - 5

dates <- seq(as.Date('1947-01-01'), by = 'year', length.out = th)

df <- data.frame(ds = dates, y = mydata[1:th, 2])

m <- prophet(df)

future <- make_future_dataframe(m, periods = 5, freq = 'year')

fc <- predict(m, future)

View(fc)

mape_ajust <- mean(abs(mydata[1:th, 2] - fc$yhat[1:th]) * 100 / mydata[1:th, 2])
mape_ajust

deb <- th + 1
fin <- nrow(mydata)

mape_prev <- mean(abs(mydata[deb:fin, 2] - fc$yhat[deb:fin]) * 100 / mydata[deb:fin, 2])
mape_prev

