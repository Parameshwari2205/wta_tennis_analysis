# Install once if needed:
# install.packages(c("dplyr", "randomForest", "e1071"))
library(dplyr)

years <- 2000:2019

# ---------- ATP ----------
atp_urls <- sprintf(
  "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_%d.csv",
  years
)

atp_list <- lapply(atp_urls, function(u) {
  message("Downloading: ", u)
  read.csv(u, stringsAsFactors = FALSE)
})

atp_df <- bind_rows(atp_list)

# ---------- WTA ----------

wta_urls <- sprintf(
  "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_matches_%d.csv",
  years
)

wta_list <- lapply(wta_urls, function(u) {
  message("Downloading: ", u)
  df <- read.csv(u, stringsAsFactors = FALSE)
  
  # Convert ALL columns to character first (safe harmonization)
  df <- mutate(df, across(everything(), as.character))
  
  df
})

# Safe bind after type harmonization
wta_df <- bind_rows(wta_list)

# Quick sanity checks
dim(atp_df)
dim(wta_df)
head(atp_df)
head(wta_df)

prep_tennis_noleak <- function(df) {
  df <- df %>%
    mutate(
      year = as.numeric(substr(tourney_date, 1, 4)),
      winner_age = as.numeric(winner_age),
      loser_age  = as.numeric(loser_age),
      winner_ht  = as.numeric(winner_ht),
      loser_ht   = as.numeric(loser_ht),
      w_ace      = as.numeric(w_ace),
      l_ace      = as.numeric(l_ace),
      w_df       = as.numeric(w_df),
      l_df       = as.numeric(l_df),
      w_svpt     = as.numeric(w_svpt),
      l_svpt     = as.numeric(l_svpt),
      w_1stIn    = as.numeric(w_1stIn),
      l_1stIn    = as.numeric(l_1stIn),
      w_1stWon   = as.numeric(w_1stWon),
      l_1stWon   = as.numeric(l_1stWon),
      w_2ndWon   = as.numeric(w_2ndWon),
      l_2ndWon   = as.numeric(l_2ndWon),
      w_bpSaved  = as.numeric(w_bpSaved),
      l_bpSaved  = as.numeric(l_bpSaved)
    ) %>%
    filter(year >= 2000 & year <= 2019) %>%
    filter(!is.na(surface)) %>%
    mutate(
      # Target: did the higher-ranked player win?
      higher_rank_wins = ifelse(as.numeric(winner_rank) < as.numeric(loser_rank), 1, 0),
      
      # REAL FEATURES
      age_diff     = winner_age - loser_age,
      height_diff  = winner_ht  - loser_ht,
      ace_diff     = w_ace      - l_ace,
      df_diff      = w_df       - l_df,
      fst_in_diff  = w_1stIn    - l_1stIn,
      fst_win_diff = w_1stWon   - l_1stWon,
      snd_win_diff = w_2ndWon   - l_2ndWon,
      bp_saved_diff = w_bpSaved - l_bpSaved,
      
      surfaceHard   = ifelse(surface == "Hard",   1, 0),
      surfaceClay   = ifelse(surface == "Clay",   1, 0),
      surfaceGrass  = ifelse(surface == "Grass",  1, 0),
      surfaceCarpet = ifelse(surface == "Carpet", 1, 0)
    ) %>%
    select(
      higher_rank_wins,
      age_diff, height_diff, ace_diff, df_diff,
      fst_in_diff, fst_win_diff, snd_win_diff, bp_saved_diff,
      surfaceHard, surfaceClay, surfaceGrass, surfaceCarpet,
      year
    ) %>%
    na.omit()
  
  return(df)
}
atp_clean <- prep_tennis_noleak(atp_df)
wta_clean <- prep_tennis_noleak(wta_df)
table(atp_clean$higher_rank_wins)
table(wta_clean$higher_rank_wins)


make_split <- function(df) {
  train <- df[df$year <= 2018, ]
  test  <- df[df$year == 2019, ]
  
  X_train <- train %>% select(-higher_rank_wins, -year)
  y_train <- train$higher_rank_wins
  
  X_test  <- test %>% select(-higher_rank_wins, -year)
  y_test  <- test$higher_rank_wins
  
  list(
    X_train = X_train,
    y_train = y_train,
    X_test  = X_test,
    y_test  = y_test
  )
}

atp_split <- make_split(atp_clean)
wta_split <- make_split(wta_clean)

log_loss <- function(y, p) {
  eps <- 1e-15
  p <- pmin(pmax(p, eps), 1 - eps)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}
brier_score <- function(y, p) mean((p - y)^2)

run_logistic_simple <- function(split) {
  train_df <- data.frame(y = split$y_train, split$X_train)
  test_df  <- data.frame(y = split$y_test,  split$X_test)
  
  # Fit model
  model <- glm(y ~ ., data = train_df, family = binomial())
  
  # Predict
  prob <- predict(model, newdata = test_df, type = "response")
  pred <- ifelse(prob >= 0.5, 1L, 0L)
  
  # Metrics
  acc <- mean(pred == test_df$y)
  cm  <- table(Actual = test_df$y, Predicted = pred)
  ll  <- log_loss(test_df$y, prob)
  br  <- brier_score(test_df$y, prob)
  
  cat("\nAccuracy:", round(acc, 3), "\n")
  cat("Log-loss:", round(ll, 3), "\n")
  cat("Brier score:", round(br, 3), "\n")
  print(cm)
  
  list(model = model, prob = prob, pred = pred,
       accuracy = acc, confusion = cm,
       logloss = ll, brier = br)
}
cat("=== ATP Logistic Regression ===\n")
atp_logit <- run_logistic_simple(atp_split)

cat("\n=== WTA Logistic Regression ===\n")
wta_logit <- run_logistic_simple(wta_split)

# Install once if needed:
# install.packages("randomForest")

library(randomForest)

atp_clean <- prep_tennis_noleak(atp_df)
wta_clean <- prep_tennis_noleak(wta_df)

atp_split <- make_split(atp_clean)
wta_split <- make_split(wta_clean)

log_loss <- function(y, p) {
  eps <- 1e-15
  p <- pmin(pmax(p, eps), 1 - eps)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}

brier_score <- function(y, p) {
  mean((p - y)^2)
}
run_rf <- function(split, ntree = 300, mtry = NULL) {
  X_train <- as.data.frame(split$X_train)
  X_test  <- as.data.frame(split$X_test)
  y_train <- as.factor(split$y_train)   # RF needs factor for classification
  y_test  <- split$y_test
  
  if (is.null(mtry)) {
    mtry <- floor(sqrt(ncol(X_train)))  # common default
  }
  
  rf_model <- randomForest(
    x = X_train,
    y = y_train,
    ntree = ntree,
    mtry = mtry,
    importance = TRUE
  )
  
  # Probabilities for class "1"
  prob <- predict(rf_model, newdata = X_test, type = "prob")[, "1"]
  pred <- ifelse(prob >= 0.5, 1L, 0L)
  
  acc <- mean(pred == y_test)
  cm  <- table(Actual = y_test, Predicted = pred)
  ll  <- log_loss(y_test, prob)
  br  <- brier_score(y_test, prob)
  
  cat("\nAccuracy:", round(acc, 3), "\n")
  cat("Log-loss:", round(ll, 3), "\n")
  cat("Brier score:", round(br, 3), "\n")
  print(cm)
  
  list(
    model = rf_model,
    prob = prob,
    pred = pred,
    accuracy = acc,
    confusion = cm,
    logloss = ll,
    brier = br,
    importance = importance(rf_model, type = 2)
  )
}
cat("=== ATP Random Forest ===\n")
atp_rf <- run_rf(atp_split, ntree = 100)

cat("\n=== WTA Random Forest ===\n")
wta_rf <- run_rf(wta_split, ntree = 100)

atp_rf$importance
wta_rf$importance
# Top features ATP
atp_imp <- as.data.frame(atp_rf$importance)
atp_imp[order(-atp_imp$MeanDecreaseGini), , drop = FALSE]

# Top features WTA
wta_imp <- as.data.frame(wta_rf$importance)
wta_imp[order(-wta_imp$MeanDecreaseGini), , drop = FALSE]

# ATP
atp_rf$accuracy
atp_rf$confusion
atp_rf$logloss
atp_rf$brier

# WTA
wta_rf$accuracy
wta_rf$confusion
wta_rf$logloss
wta_rf$brier

library(ggplot2)

calibration_df <- function(y_true, y_prob, n_bins = 10) {
  df <- data.frame(y_true = y_true, y_prob = y_prob)
  
  df$bin <- cut(
    df$y_prob,
    breaks = seq(0, 1, length.out = n_bins + 1),
    include.lowest = TRUE
  )
  
  calib <- df %>%
    group_by(bin) %>%
    summarise(
      mean_pred = mean(y_prob),
      frac_pos  = mean(y_true),
      .groups = "drop"
    ) %>%
    na.omit()
  
  calib
}

# ATP calibration for RF
calib_atp_rf <- calibration_df(atp_split$y_test, atp_rf$prob)

# WTA calibration for RF
calib_wta_rf <- calibration_df(wta_split$y_test, wta_rf$prob)

# Plot ATP
ggplot(calib_atp_rf, aes(x = mean_pred, y = frac_pos)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  geom_line() +
  geom_point() +
  labs(
    title = "Calibration Curve – ATP Random Forest",
    x = "Predicted probability (binned)",
    y = "Observed frequency"
  ) +
  coord_equal()

# Plot WTA
ggplot(calib_wta_rf, aes(x = mean_pred, y = frac_pos)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  geom_line() +
  geom_point() +
  labs(
    title = "Calibration Curve – WTA Random Forest",
    x = "Predicted probability (binned)",
    y = "Observed frequency"
  ) +
  coord_equal()

rf_compare <- data.frame(
  Tour     = c("ATP", "WTA"),
  Accuracy = c(atp_rf$accuracy, wta_rf$accuracy),
  LogLoss  = c(atp_rf$logloss,  wta_rf$logloss),
  Brier    = c(atp_rf$brier,    wta_rf$brier)
)
rf_compare
atp_rf$accuracy; atp_rf$confusion
wta_rf$accuracy; wta_rf$confusion
rf_compare
#elo

# install.packages("xgboost")   # run once if needed
library(xgboost)
log_loss <- function(y, p) {
  eps <- 1e-15
  p <- pmin(pmax(p, eps), 1 - eps)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}

brier_score <- function(y, p) {
  mean((p - y)^2)
}
run_xgb <- function(split, nrounds = 200, eta = 0.1, max_depth = 4) {
  X_train <- as.matrix(split$X_train)
  y_train <- split$y_train
  
  X_test <- as.matrix(split$X_test)
  y_test <- split$y_test
  
  dtrain <- xgb.DMatrix(data = X_train, label = y_train)
  dtest  <- xgb.DMatrix(data = X_test,  label = y_test)
  
  params <- list(
    objective = "binary:logistic",
    eval_metric = "logloss",
    eta = eta,
    max_depth = max_depth
  )
  
  xgb_model <- xgb.train(
    params = params,
    data = dtrain,
    nrounds = nrounds,
    verbose = 0
  )
  
  prob <- predict(xgb_model, dtest)
  pred <- ifelse(prob >= 0.5, 1L, 0L)
  
  acc <- mean(pred == y_test)
  cm  <- table(Actual = y_test, Predicted = pred)
  ll  <- log_loss(y_test, prob)
  br  <- brier_score(y_test, prob)
  
  cat("XGBoost Accuracy:", round(acc, 3), "\n")
  cat("Log-loss:", round(ll, 3), "\n")
  cat("Brier score:", round(br, 3), "\n")
  print(cm)
  
  list(
    model = xgb_model,
    prob = prob,
    pred = pred,
    accuracy = acc,
    confusion = cm,
    logloss = ll,
    brier = br,
    importance = xgb.importance(model = xgb_model)
  )
}
cat("=== ATP XGBoost ===\n")
atp_xgb <- run_xgb(atp_split)

cat("\n=== WTA XGBoost ===\n")
wta_xgb <- run_xgb(wta_split)
atp_xgb$importance
wta_xgb$importance

library(dplyr)
library(ggplot2)

calibration_df <- function(y_true, y_prob, n_bins = 10) {
  df <- data.frame(y_true = y_true, y_prob = y_prob)
  
  df$bin <- cut(
    df$y_prob,
    breaks = seq(0, 1, length.out = n_bins + 1),
    include.lowest = TRUE
  )
  
  calib <- df %>%
    group_by(bin) %>%
    summarise(
      mean_pred = mean(y_prob),
      frac_pos  = mean(y_true),
      .groups = "drop"
    ) %>%
    na.omit()
  
  return(calib)
}

plot_calibration <- function(calib_df, title) {
  ggplot(calib_df, aes(x = mean_pred, y = frac_pos)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
    geom_line(size = 1.2) +
    geom_point(size = 2) +
    coord_equal() +
    labs(
      title = title,
      x = "Predicted probability",
      y = "Observed win frequency"
    ) +
    theme_minimal(base_size = 14)
}
# ATP Logistic
calib_atp_logit <- calibration_df(atp_split$y_test, atp_logit$prob)
plot_calibration(calib_atp_logit, "ATP – Logistic Regression")

# ATP Random Forest
calib_atp_rf <- calibration_df(atp_split$y_test, atp_rf$prob)
plot_calibration(calib_atp_rf, "ATP – Random Forest")

# ATP XGBoost
calib_atp_xgb <- calibration_df(atp_split$y_test, atp_xgb$prob)
plot_calibration(calib_atp_xgb, "ATP – XGBoost")

# WTA Logistic
calib_wta_logit <- calibration_df(wta_split$y_test, wta_logit$prob)
plot_calibration(calib_wta_logit, "WTA – Logistic Regression")

# WTA Random Forest
calib_wta_rf <- calibration_df(wta_split$y_test, wta_rf$prob)
plot_calibration(calib_wta_rf, "WTA – Random Forest")

# WTA XGBoost
calib_wta_xgb <- calibration_df(wta_split$y_test, wta_xgb$prob)
plot_calibration(calib_wta_xgb, "WTA – XGBoost")

ggsave("calib_atp_logit.png", plot_calibration(calib_atp_logit, "ATP – Logistic"))
ggsave("calib_atp_rf.png", plot_calibration(calib_atp_rf, "ATP – Random Forest"))
ggsave("calib_atp_xgb.png", plot_calibration(calib_atp_xgb, "ATP – XGBoost"))

ggsave("calib_wta_logit.png", plot_calibration(calib_wta_logit, "WTA – Logistic"))
ggsave("calib_wta_rf.png", plot_calibration(calib_wta_rf, "WTA – Random Forest"))
ggsave("calib_wta_xgb.png", plot_calibration(calib_wta_xgb, "WTA – XGBoost"))


atp_logit$accuracy
atp_logit$confusion

wta_logit$accuracy
wta_logit$confusion

atp_rf$accuracy
atp_rf$confusion

wta_rf$accuracy
wta_rf$confusion


atp_xgb$accuracy
atp_xgb$confusion
wta_xgb$accuracy
wta_xgb$confusion
#elo
atp_df   # ATP matches 2000–2019
wta_df   # WTA matches 2000–2019
log_loss <- function(y_true, p_hat) {
  eps <- 1e-15
  p_hat <- pmin(pmax(p_hat, eps), 1 - eps)
  -mean(y_true * log(p_hat) + (1 - y_true) * log(1 - p_hat))
}

brier_score <- function(y_true, p_hat) {
  mean((p_hat - y_true)^2)
}
compute_elo <- function(df, K = 32, base_rating = 1500) {
  # Ensure date + year
  df$tourney_date <- as.character(df$tourney_date)
  df$year <- as.numeric(substr(df$tourney_date, 1, 4))
  
  # Keep only 2000–2019 and valid IDs
  df <- df[!is.na(df$winner_id) & !is.na(df$loser_id), ]
  df <- df[df$year >= 2000 & df$year <= 2019, ]
  
  # Sort in strict chronological order (date then match_num)
  if (!"match_num" %in% names(df)) df$match_num <- 1L
  df <- df[order(df$tourney_date, df$match_num), ]
  
  n <- nrow(df)
  w_elo_pre  <- numeric(n)
  l_elo_pre  <- numeric(n)
  p_win_elo  <- numeric(n)
  
  # Named rating vector
  ratings <- numeric(0)
  names(ratings) <- character(0)
  
  for (i in seq_len(n)) {
    wid <- as.character(df$winner_id[i])
    lid <- as.character(df$loser_id[i])
    
    # Current ratings (or base if unseen)
    r_w <- if (!is.na(ratings[wid])) ratings[wid] else base_rating
    r_l <- if (!is.na(ratings[lid])) ratings[lid] else base_rating
    
    # Store pre-match ratings
    w_elo_pre[i] <- r_w
    l_elo_pre[i] <- r_l
    
    # Expected win prob for winner
    exp_w <- 1 / (1 + 10^((r_l - r_w) / 400))
    p_win_elo[i] <- exp_w
    
    # Update ratings after match (winner gets S=1, loser S=0)
    r_w_new <- r_w + K * (1 - exp_w)
    r_l_new <- r_l + K * (0 - (1 - exp_w))
    
    ratings[wid] <- r_w_new
    ratings[lid] <- r_l_new
  }
  
  df$w_elo_pre <- w_elo_pre
  df$l_elo_pre <- l_elo_pre
  df$elo_p_win <- p_win_elo  # probability that the actual winner wins
  
  df
}
evaluate_elo <- function(df_elo, test_year = 2019) {
  test <- df_elo[df_elo$year == test_year, ]
  
  if (nrow(test) == 0) stop("No matches found for test_year in df_elo")
  
  # Actual outcome: winner wins (1 for every row)
  y_true <- rep(1L, nrow(test))
  p_hat  <- test$elo_p_win
  
  # Elo predicted winner vs loser
  y_pred <- ifelse(p_hat >= 0.5, 1L, 0L)  # 1 = Elo chose actual winner
  
  acc <- mean(y_pred == y_true)
  ll  <- log_loss(y_true, p_hat)
  br  <- brier_score(y_true, p_hat)
  
  list(
    accuracy = acc,
    logloss  = ll,
    brier    = br,
    n_test   = nrow(test)
  )
}
run_elo_pipeline <- function(df_raw, tour_name = "ATP") {
  cat("\n================", tour_name, "ELO PIPELINE ================\n")
  
  df_elo <- compute_elo(df_raw, K = 32, base_rating = 1500)
  res    <- evaluate_elo(df_elo, test_year = 2019)
  
  cat("Total test matches:", res$n_test, "\n")
  cat("Elo Accuracy:", round(res$accuracy, 3), "\n")
  cat("Elo Log-loss:", round(res$logloss, 3), "\n")
  cat("Elo Brier score:", round(res$brier, 3), "\n")
  
  invisible(list(df_elo = df_elo, metrics = res))
}
# Make sure atp_df and wta_df are loaded (raw Jeff Sackmann data)

atp_elo_results <- run_elo_pipeline(atp_df,  tour_name = "ATP")
wta_elo_results <- run_elo_pipeline(wta_df,  tour_name = "WTA")

# If you want just the metrics:
atp_elo_results$metrics
wta_elo_results$metrics


#calibration

library(ggplot2)

calibration_curve_df <- function(y_true, y_prob, n_bins = 10) {
  df <- data.frame(y_true = y_true, y_prob = y_prob)
  
  df$bin <- cut(
    df$y_prob,
    breaks = seq(0, 1, length.out = n_bins + 1),
    include.lowest = TRUE
  )
  
  df %>%
    group_by(bin) %>%
    summarise(
      mean_pred = mean(y_prob),
      frac_pos  = mean(y_true),
      count     = n(),
      .groups = "drop"
    )
}
# ATP Logistic Regression
calib_atp_logit <- calibration_curve_df(atp_split$y_test, atp_logit$prob)

# WTA Logistic Regression
calib_wta_logit <- calibration_curve_df(wta_split$y_test, wta_logit$prob)
# ATP XGBoost
calib_atp_xgb <- calibration_curve_df(atp_split$y_test, atp_xgb$prob)

# WTA XGBoost
calib_wta_xgb <- calibration_curve_df(wta_split$y_test, wta_xgb$prob)
# ATP Elo
df_atp_elo_2019 <- atp_elo_results$df_elo %>% filter(year == 2019)
calib_atp_elo <- calibration_curve_df(rep(1, nrow(df_atp_elo_2019)),
                                      df_atp_elo_2019$elo_p_win)

# WTA Elo
df_wta_elo_2019 <- wta_elo_results$df_elo %>% filter(year == 2019)
calib_wta_elo <- calibration_curve_df(rep(1, nrow(df_wta_elo_2019)),
                                      df_wta_elo_2019$elo_p_win)
plot_calibration <- function(calib_df, model_name, tour_name) {
  ggplot(calib_df, aes(x = mean_pred, y = frac_pos)) +
    geom_line(color = "blue", size = 1) +
    geom_point(size = 3) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color="red") +
    labs(
      title = paste(model_name, "Calibration Curve -", tour_name),
      x = "Predicted Probability",
      y = "Observed Frequency"
    ) +
    theme_minimal(base_size = 14)
}
plot_calibration(calib_atp_logit, "Logistic Regression", "ATP")
plot_calibration(calib_atp_xgb,   "XGBoost", "ATP")
plot_calibration(calib_atp_elo,   "Elo Rating", "ATP")
plot_calibration(calib_wta_logit, "Logistic Regression", "WTA")
plot_calibration(calib_wta_xgb,   "XGBoost", "WTA")
plot_calibration(calib_wta_elo,   "Elo Rating", "WTA")
