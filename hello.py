import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import mysql.connector
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt
from sklearn.linear_model import LinearRegression
from pandas import Timestamp
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

class ProfessionalTheme:
    COLORS = {
        'primary': '#2C3E50',
        'secondary': '#34495E',
        'accent': '#3498DB',
        'success': '#27AE60',
        'warning': '#F39C12',
        'danger': '#E74C3C',
        'light': '#ECF0F1',
        'dark': '#2C3E50',
        'text_light': '#FFFFFF',
        'text_dark': '#2C3E50',
        'background': '#F8F9FA',
        'card_bg': '#FFFFFF'
    }
    
    FONTS = {
        'title': ('Segoe UI', 16, 'bold'),
        'heading': ('Segoe UI', 12, 'bold'),
        'subheading': ('Segoe UI', 10, 'bold'),
        'body': ('Segoe UI', 9),
        'small': ('Segoe UI', 8)
    }

class CardFrame(ttk.Frame):
    def __init__(self, parent, title="", **kwargs):
        super().__init__(parent, **kwargs)
        self.configure(style="Card.TFrame")
        
        if title:
            title_label = ttk.Label(self, text=title, font=ProfessionalTheme.FONTS['heading'],
                                   foreground=ProfessionalTheme.COLORS['primary'])
            title_label.pack(side="top", fill="x", padx=10, pady=(10, 5))
        
        self.content_frame = ttk.Frame(self)
        self.content_frame.pack(fill="both", expand=True, padx=10, pady=5)

def get_data():
    conn = mysql.connector.connect(
        host="localhost",
        user="root",      # change if needed
        password="",      # change if needed
        database="indicators"
    )
    query = """SELECT year, month, job_vacancies, registered_applicants,
                      referred_applicants, placed_applicants
               FROM indicators"""
    df = pd.read_sql(query, conn)
    conn.close()

    df["date"] = pd.to_datetime(df["year"].astype(str) + "-" +
                                df["month"].astype(str).str.zfill(2) + "-01")
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df = df.set_index("date")
    return df

def add_data_to_db(year, month, job_vacancies, registered_applicants, referred_applicants, placed_applicants):
    """Add new data to the database"""
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",
            database="indicators"
        )
        cursor = conn.cursor()
        
        check_query = "SELECT * FROM indicators WHERE year = %s AND month = %s"
        cursor.execute(check_query, (year, month))
        existing_data = cursor.fetchone()
        
        if existing_data:
            update_query = """UPDATE indicators 
                             SET job_vacancies = %s, registered_applicants = %s, 
                                 referred_applicants = %s, placed_applicants = %s
                             WHERE year = %s AND month = %s"""
            cursor.execute(update_query, (job_vacancies, registered_applicants, referred_applicants, placed_applicants, year, month))
        else:
            insert_query = """INSERT INTO indicators 
                             (year, month, job_vacancies, registered_applicants, referred_applicants, placed_applicants)
                             VALUES (%s, %s, %s, %s, %s, %s)"""
            cursor.execute(insert_query, (year, month, job_vacancies, registered_applicants, referred_applicants, placed_applicants))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Database error: {e}")
        return False

def linear_regression_forecast(series, periods=12):
    """Linear regression forecasting"""
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, None
    
    series = series.dropna()
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, None
    
    try:
        X = np.arange(len(series)).reshape(-1, 1) 
        y = series.values

        model = LinearRegression()
        model.fit(X, y)
        
        last_index = len(series)
        future_indices = np.arange(last_index, last_index + periods).reshape(-1, 1)
        forecast_values = model.predict(future_indices)

        last_date = series.index[-1]
        forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                     periods=periods, freq='MS')
        forecast_series = pd.Series(forecast_values, index=forecast_index)
        
        fitted_values = model.predict(X)
        smoothed_series = pd.Series(fitted_values, index=series.index)
        
        metrics = {
            'model_type': 'Linear Regression',
            'r_squared': model.score(X, y),
            'slope': model.coef_[0],
            'intercept': model.intercept_
        }
        
        return forecast_series, smoothed_series, metrics, model
        
    except Exception as e:
        print(f"Linear regression failed: {e}")
        last_value = series.iloc[-1]
        last_date = series.index[-1]
        forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                     periods=periods, freq='MS')
        forecast_series = pd.Series([last_value] * periods, index=forecast_index)
        return forecast_series, pd.Series(dtype=float), {'model_type': 'Fallback (Last Value)'}, None

def _ensure_datetime_forecast_index(forecast_series, history_index):
    """Force forecast outputs onto a datetime index when the history is dated."""
    if not isinstance(history_index, pd.DatetimeIndex):
        return forecast_series

    if isinstance(forecast_series.index, pd.DatetimeIndex):
        return forecast_series

    inferred_freq = history_index.freq or pd.infer_freq(history_index) or "MS"
    offset = pd.tseries.frequencies.to_offset(inferred_freq)
    start = history_index[-1] + offset
    forecast_index = pd.date_range(start=start, periods=len(forecast_series), freq=inferred_freq)
    return pd.Series(forecast_series.to_numpy(), index=forecast_index)

def enhanced_holt_winters_forecast(series, periods=12, seasonal_periods=12, 
                                 include_smoothed=True, optimize=True):
    """
    Enhanced Holt-Winters forecasting with proper trend and seasonality
    """
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, None

    series = series.dropna()
    
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, None
    
    metrics = {}
    best_forecast = pd.Series(dtype=float)
    best_smoothed = pd.Series(dtype=float)
    best_model = None
    
    data_length = len(series)
    
    try:
        # Try different model configurations based on data length
        if data_length >= seasonal_periods * 2:
            # Enough data for full Holt-Winters with seasonality
            try:
                # Try additive seasonality first
                model = ExponentialSmoothing(
                    series, 
                    trend='add', 
                    seasonal='add', 
                    seasonal_periods=seasonal_periods,
                    initialization_method='estimated'
                )
                fit = model.fit()
                forecast = fit.forecast(periods)
                forecast = _ensure_datetime_forecast_index(forecast, series.index)
                best_forecast = forecast
                best_model = fit
                metrics['model_type'] = 'Holt-Winters (Additive Seasonality)'
                
            except Exception as e:
                # Fall back to multiplicative seasonality
                try:
                    model = ExponentialSmoothing(
                        series, 
                        trend='add', 
                        seasonal='mul', 
                        seasonal_periods=seasonal_periods,
                        initialization_method='estimated'
                    )
                    fit = model.fit()
                    forecast = fit.forecast(periods)
                    forecast = _ensure_datetime_forecast_index(forecast, series.index)
                    best_forecast = forecast
                    best_model = fit
                    metrics['model_type'] = 'Holt-Winters (Multiplicative Seasonality)'
                except Exception as e2:
                    # Fall back to non-seasonal but with trend
                    model = ExponentialSmoothing(
                        series, 
                        trend='add', 
                        seasonal=None,
                        initialization_method='estimated'
                    )
                    fit = model.fit()
                    forecast = fit.forecast(periods)
                    forecast = _ensure_datetime_forecast_index(forecast, series.index)
                    best_forecast = forecast
                    best_model = fit
                    metrics['model_type'] = 'Holt (Additive Trend)'
        
        elif data_length >= 6:
            # Not enough for seasonality, but enough for trend
            try:
                # Try additive trend
                model = ExponentialSmoothing(
                    series, 
                    trend='add', 
                    seasonal=None,
                    initialization_method='estimated'
                )
                fit = model.fit()
                forecast = fit.forecast(periods)
                forecast = _ensure_datetime_forecast_index(forecast, series.index)
                best_forecast = forecast
                best_model = fit
                metrics['model_type'] = 'Holt (Additive Trend)'
                
            except Exception as e:
                # Try multiplicative trend
                try:
                    model = ExponentialSmoothing(
                        series, 
                        trend='mul', 
                        seasonal=None,
                        initialization_method='estimated'
                    )
                    fit = model.fit()
                    forecast = fit.forecast(periods)
                    forecast = _ensure_datetime_forecast_index(forecast, series.index)
                    best_forecast = forecast
                    best_model = fit
                    metrics['model_type'] = 'Holt (Multiplicative Trend)'
                except Exception as e2:
                    # Fall back to simple exponential smoothing
                    model = ExponentialSmoothing(
                        series, 
                        trend=None, 
                        seasonal=None,
                        initialization_method='estimated'
                    )
                    fit = model.fit()
                    forecast = fit.forecast(periods)
                    forecast = _ensure_datetime_forecast_index(forecast, series.index)
                    best_forecast = forecast
                    best_model = fit
                    metrics['model_type'] = 'Simple Exponential Smoothing'
        
        else:
            # Very little data - use simple methods
            try:
                model = ExponentialSmoothing(
                    series, 
                    trend=None, 
                    seasonal=None,
                    initialization_method='estimated'
                )
                fit = model.fit()
                forecast = fit.forecast(periods)
                forecast = _ensure_datetime_forecast_index(forecast, series.index)
                best_forecast = forecast
                best_model = fit
                metrics['model_type'] = 'Simple Exponential Smoothing'
            except Exception as e:
                # Ultimate fallback - use trend from last few points
                if len(series) >= 3:
                    # Calculate simple linear trend from last 3 points
                    last_points = series.iloc[-3:]
                    x = np.arange(len(last_points))
                    slope = np.polyfit(x, last_points.values, 1)[0]
                    last_value = series.iloc[-1]
                    
                    forecast_values = []
                    for i in range(1, periods + 1):
                        forecast_values.append(last_value + (slope * i))
                    
                    last_date = series.index[-1]
                    forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                                 periods=periods, freq='MS')
                    best_forecast = pd.Series(forecast_values, index=forecast_index)
                    metrics['model_type'] = 'Linear Trend (Last 3 points)'
                else:
                    # Just use last value
                    last_value = series.iloc[-1]
                    last_date = series.index[-1]
                    forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                                 periods=periods, freq='MS')
                    best_forecast = pd.Series([last_value] * periods, index=forecast_index)
                    metrics['model_type'] = 'Last Value'
            
    except Exception as e:
        print(f"All forecasting methods failed: {e}")
        # Final fallback
        last_value = series.iloc[-1] if len(series) > 0 else 0
        last_date = series.index[-1]
        forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                     periods=periods, freq='MS')
        best_forecast = pd.Series([last_value] * periods, index=forecast_index)
        metrics['model_type'] = 'Fallback (Last Value)'
    
    # Get smoothed values if requested and model is available
    if include_smoothed and best_model is not None and hasattr(best_model, 'fittedvalues'):
        try:
            best_smoothed = pd.Series(best_model.fittedvalues, index=series.index)
        except:
            best_smoothed = pd.Series(dtype=float)
    
    return best_forecast, best_smoothed, metrics, best_model

def backtest_forecast(series, forecast_date, periods=12, seasonal_periods=12, use_linear_regression=False):
    """
    Backtest forecasting accuracy by creating a forecast from a past date
    and comparing with actual data
    """
    # Get data up to the forecast date
    train_data = series[series.index <= forecast_date]
    
    if len(train_data) < 2:
        return None, None, {}
    
    # Generate forecast from that date
    if use_linear_regression:
        forecast, _, metrics, _ = linear_regression_forecast(train_data, periods=periods)
    else:
        forecast, _, metrics, _ = enhanced_holt_winters_forecast(
            train_data, periods=periods, seasonal_periods=seasonal_periods
        )
    
    # Get actual data for the forecast period
    actual_start = forecast_date + pd.DateOffset(months=1)
    actual_end = forecast_date + pd.DateOffset(months=periods)
    actual_data = series[(series.index >= actual_start) & (series.index <= actual_end)]
    
    if len(actual_data) == 0 or len(forecast) == 0:
        return None, None, {}
    
    # Align forecast and actual data by index
    common_dates = forecast.index.intersection(actual_data.index)
    if len(common_dates) == 0:
        return None, None, {}
    
    forecast_aligned = forecast[common_dates]
    actual_aligned = actual_data[common_dates]
    
    # Calculate accuracy metrics
    accuracy_metrics = {}
    if len(forecast_aligned) > 0:
        accuracy_metrics['mse'] = mean_squared_error(actual_aligned, forecast_aligned)
        accuracy_metrics['mae'] = mean_absolute_error(actual_aligned, forecast_aligned)
        accuracy_metrics['rmse'] = np.sqrt(accuracy_metrics['mse'])
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        try:
            accuracy_metrics['mape'] = mean_absolute_percentage_error(actual_aligned, forecast_aligned) * 100
        except:
            accuracy_metrics['mape'] = float('inf')
        
        # Calculate bias (average error)
        accuracy_metrics['bias'] = (forecast_aligned - actual_aligned).mean()
        
        # Calculate accuracy percentage (1 - MAPE/100)
        accuracy_metrics['accuracy_pct'] = max(0, 100 - accuracy_metrics['mape'])
    
    return forecast_aligned, actual_aligned, accuracy_metrics

import matplotlib.dates as mdates

def forecast_plot(indicator, view_mode, start_year, start_month, end_year, end_month, 
                 compare_years=None, show_smoothed=True, show_backtest=False, 
                 backtest_date=None, use_linear_regression=False):
    df_full = get_data()
    indicators_list = ["job_vacancies", "registered_applicants", "referred_applicants", "placed_applicants"]
    chosen = indicators_list if indicator == "All" else [indicator]

    colors = {
        "job_vacancies": "tab:blue",
        "registered_applicants": "tab:orange",
        "referred_applicants": "tab:green",
        "placed_applicants": "tab:red"
    }

    # Create display range with month precision - FIXED: Use exact range for visualization
    display_start = Timestamp(int(start_year), int(start_month), 1)
    
    # Calculate end date - last day of the selected end month
    if int(end_month) == 12:
        end_date = Timestamp(int(end_year), 12, 31)
    else:
        end_date = Timestamp(int(end_year), int(end_month) + 1, 1) - pd.Timedelta(days=1)
    
    display_end = end_date

    # Resample rule
    view_mode = view_mode.capitalize()
    freq_map = {"Monthly": "MS", "Quarterly": "QS", "Yearly": "AS"}
    freq = freq_map.get(view_mode, "MS")

    # Create figure - adjust size based on what we're showing
    if (compare_years and len(compare_years) == 2) or show_backtest:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(15, 8))
        ax2 = None

    forecasts_out = {}
    model_info_text = ""
    backtest_info_text = ""

    # Main plot (historical + forecast + smoothed) on first subplot
    for ind in chosen:
        color = colors.get(ind, "black")
        series_full = df_full[ind].sort_index().dropna()
        if series_full.empty:
            ax1.text(0.5, 0.5, f"No data for {ind}", transform=ax1.transAxes, ha="center")
            continue

        # FIXED: Use full historical data for calculations, but only display selected range
        # Resample historical data to view frequency (for display)
        if freq != "MS":
            hist_plot = series_full.resample(freq).sum()
        else:
            hist_plot = series_full.copy()

        if hist_plot.empty:
            continue

        # Enhanced forecast generation - use FULL data for forecasting
        last_obs = series_full.index.max()  # Use full data's last observation
        last_val = series_full.iloc[-1] if not series_full.empty else 0
        
        # Determine periods based on view frequency
        if freq == "MS":       # Monthly
            periods = 12
        elif freq == "QS":     # Quarterly
            periods = 4
        elif freq == "AS":     # Yearly
            periods = 1
        else:
            periods = 12

        # Generate forecast based on selected model - use FULL data
        if use_linear_regression:
            forecast_series, smoothed_series, metrics, best_model = linear_regression_forecast(
                series_full, periods=periods
            )
        else:
            forecast_series, smoothed_series, metrics, best_model = enhanced_holt_winters_forecast(
                series_full, periods=periods, seasonal_periods=12
            )

        # Store forecast results
        forecasts_out[ind] = {
            'forecast': forecast_series,
            'smoothed': smoothed_series,
            'metrics': metrics,
            'model': best_model
        }

        # Build model info text (REMOVED from chart display)
        if metrics.get('model_type'):
            if use_linear_regression and 'r_squared' in metrics:
                model_info_text += f"{ind}: {metrics['model_type']} (R²: {metrics['r_squared']:.3f})\n"
            else:
                model_info_text += f"{ind}: {metrics['model_type']}\n"

        # For Linear Regression: Plot the complete linear trend line
        if use_linear_regression and 'complete_trend' in metrics:
            complete_trend = metrics['complete_trend']
            
            # Filter to display range for visualization only
            complete_trend_display = complete_trend[
                (complete_trend.index >= display_start) & 
                (complete_trend.index <= display_end)
            ]
            
            if not complete_trend_display.empty:
                # Plot the complete linear trend (historical + forecast as one continuous line)
                ax1.plot(complete_trend_display.index, complete_trend_display.values,
                        linewidth=3, color=color, linestyle="-", alpha=0.9,
                        label=f"{ind} (Linear Trend)")
                
                # Plot historical data as a clean line (no markers) - within display range
                hist_display = hist_plot[
                    (hist_plot.index >= display_start) & 
                    (hist_plot.index <= display_end)
                ]
                if not hist_display.empty:
                    ax1.plot(hist_display.index, hist_display.values, linewidth=2, color=color, 
                            linestyle="-", alpha=0.7, label=f"{ind} (Historical)")
        
        else:
            # Original plotting for Holt-Winters models
            # Plot historical data within display range
            hist_display = hist_plot[
                (hist_plot.index >= display_start) & 
                (hist_plot.index <= display_end)
            ]
            if not hist_display.empty:
                ax1.plot(hist_display.index, hist_display.values, linewidth=2, color=color, 
                        linestyle="-", alpha=0.7, label=f"{ind} (Historical)")

            # Plot smoothed values if available AND if user wants to see them
            if show_smoothed and not smoothed_series.empty:
                # Filter smoothed series to display range and resample if needed
                smoothed_display = smoothed_series[
                    (smoothed_series.index >= display_start) & 
                    (smoothed_series.index <= display_end)
                ]
                if freq != "MS" and not smoothed_display.empty:
                    smoothed_display = smoothed_display.resample(freq).mean()
                
                if not smoothed_display.empty:
                    ax1.plot(smoothed_display.index, smoothed_display.values,
                            linewidth=2, color=color, linestyle=":", alpha=0.8,
                            label=f"{ind} (Smoothed)")

            # Plot forecast within display range
            if not forecast_series.empty:
                # Create connection point from last historical to first forecast
                forecast_with_connection = pd.concat([
                    pd.Series([last_val], index=[last_obs]),
                    forecast_series
                ])

                # Clip forecast to the selected date range for visualization.
                # Some datasets can produce mixed index types here, so fall back
                # to the forecast series itself instead of crashing on sort/slice.
                try:
                    forecast_with_connection = forecast_with_connection.sort_index()
                    forecast_display = forecast_with_connection[
                        (forecast_with_connection.index >= display_start) &
                        (forecast_with_connection.index <= display_end)
                    ]
                except TypeError:
                    forecast_display = forecast_series[
                        (forecast_series.index >= display_start) &
                        (forecast_series.index <= display_end)
                    ]
                except Exception:
                    forecast_display = forecast_series
    
                if not forecast_display.empty:
                    ax1.plot(forecast_display.index, forecast_display.values,
                            linewidth=3, color=color, linestyle="--", alpha=0.9,
                            label=f"{ind} (Forecast)")

                    # Add confidence interval (simplified) - within display range
                    if len(forecast_series) > 0:
                        try:
                            # Better confidence interval using historical residuals
                            if best_model is not None and hasattr(best_model, 'fittedvalues'):
                                residuals = series_full - best_model.fittedvalues
                                std_error = residuals.std()
                            else:
                                # Fallback to percentage-based confidence
                                std_error = series_full.std() * 0.1
                            
                            confidence_upper = forecast_series + (1.96 * std_error)
                            confidence_lower = forecast_series - (1.96 * std_error)
                            # Ensure confidence bounds don't go negative for positive-only data
                            confidence_lower = confidence_lower.clip(lower=0)
                            
                            # Filter confidence intervals to display range
                            confidence_upper_display = confidence_upper[
                                (confidence_upper.index >= display_start) & 
                                (confidence_upper.index <= display_end)
                            ]
                            confidence_lower_display = confidence_lower[
                                (confidence_lower.index >= display_start) & 
                                (confidence_lower.index <= display_end)
                            ]
                            
                            if not confidence_upper_display.empty and not confidence_lower_display.empty:
                                ax1.fill_between(confidence_upper_display.index, 
                                               confidence_lower_display, 
                                               confidence_upper_display,
                                               color=color, alpha=0.15, label=f"{ind} (95% Confidence Interval)")
                        except:
                            # Skip confidence interval if calculation fails
                            pass

        # Backtesting: Compare forecast with actual data
        if show_backtest and backtest_date and ax2 is not None:
            backtest_forecast_series, backtest_actual_series, backtest_metrics = backtest_forecast(
                series_full, backtest_date, periods=periods, use_linear_regression=use_linear_regression
            )
            
            if backtest_forecast_series is not None and backtest_actual_series is not None:
                # Plot backtest forecast as clean line
                ax2.plot(backtest_forecast_series.index, backtest_forecast_series.values,
                        linewidth=2, color=color, linestyle="--", alpha=0.8,
                        label=f"{ind} (Backtest Forecast)")
                
                # Plot actual data for backtest period as clean line
                ax2.plot(backtest_actual_series.index, backtest_actual_series.values,
                        linewidth=2, color=color, linestyle="-", alpha=0.8,
                        label=f"{ind} (Actual)")
                
                # Build backtest info text
                if backtest_metrics:
                    accuracy_info = f"Acc: {backtest_metrics.get('accuracy_pct', 0):.1f}%"
                    backtest_info_text += f"{ind}: {accuracy_info}, RMSE: {backtest_metrics.get('rmse', 0):.0f}\n"

    # Format main chart title
    start_month_name = pd.to_datetime(f"{start_year}-{start_month}-01").strftime("%B")
    end_month_name = pd.to_datetime(f"{end_year}-{end_month}-01").strftime("%B")
    
    # Update title to reflect model type and smoothed values
    model_type = "Linear Regression" if use_linear_regression else "Holt-Winters"
    smoothed_status = "with Smoothed Values" if show_smoothed and not use_linear_regression else ""
    main_title = f"{model_type} Forecast {smoothed_status} — {view_mode} view\n({start_month_name} {start_year} to {end_month_name} {end_year})"
    ax1.set_title(main_title, fontsize=14, pad=20)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Value")
    ax1.grid(True, alpha=0.3)
    
    # FIXED: Set the x-axis limits to exactly the selected date range
    ax1.set_xlim(display_start, display_end)

    # NEW: Format X-axis to show month names and years
    if freq == "MS":  # Monthly view
        # Set major locator to show every month
        ax1.xaxis.set_major_locator(mdates.MonthLocator())
        # Format as "January 2025", "February 2025", etc.
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%B %Y'))
        # Rotate labels for better readability
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    elif freq == "QS":  # Quarterly view
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    elif freq == "AS":  # Yearly view
        ax1.xaxis.set_major_locator(mdates.YearLocator())
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    # Remove duplicate legend entries for main chart and place outside - FIXED LEGEND
    handles1, labels1 = ax1.get_legend_handles_labels()
    by_label1 = dict(zip(labels1, handles1))
    if by_label1:
        # FIXED: Movable legend
        legend1 = ax1.legend(by_label1.values(), by_label1.keys(), 
                           loc='upper left', bbox_to_anchor=(1.02, 1),
                           fontsize=9, frameon=True, fancybox=True, shadow=True,
                           borderpad=1, labelspacing=1)
        # ADDED: Make legend draggable
        legend1.set_draggable(True)
    
    # REMOVED: Model information text box from chart
    
    # Configure backtest chart if enabled
    if show_backtest and ax2 is not None:
        ax2.set_title(f"Forecast Accuracy Test (Forecast from {backtest_date.strftime('%b %Y')})", fontsize=13)
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Value")
        ax2.grid(True, alpha=0.3)
        
        # Apply same date formatting to backtest chart
        if freq == "MS":
            ax2.xaxis.set_major_locator(mdates.MonthLocator())
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%B %Y'))
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        elif freq == "QS":
            ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        elif freq == "AS":
            ax2.xaxis.set_major_locator(mdates.YearLocator())
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        
        # Remove duplicate legend entries for backtest chart and place outside - FIXED LEGEND
        handles2, labels2 = ax2.get_legend_handles_labels()
        by_label2 = dict(zip(labels2, handles2))
        if by_label2:
            # FIXED: Movable legend
            legend2 = ax2.legend(by_label2.values(), by_label2.keys(), 
                               loc='upper left', bbox_to_anchor=(1.02, 1),
                               fontsize=9, frameon=True, fancybox=True, shadow=True,
                               borderpad=1, labelspacing=1)
            # ADDED: Make legend draggable
            legend2.set_draggable(True)
        
        # Add backtest accuracy information
        if backtest_info_text:
            ax2.text(0.02, 0.98, f"Backtest Accuracy:\n{backtest_info_text}", transform=ax2.transAxes,
                    verticalalignment='top', fontsize=8, bbox=dict(boxstyle="round,pad=0.3", 
                    facecolor="lightyellow", alpha=0.7))
    
    # Handle year comparison if not showing backtest
    elif compare_years and len(compare_years) == 2 and ax2 is not None:
        year1, year2 = compare_years
        older_year = min(year1, year2)
        newer_year = max(year1, year2)
        
        comparison_data = {}
        # Extract data for comparison years
        for year in [older_year, newer_year]:
            year_start = Timestamp(year, 1, 1)
            year_end = Timestamp(year, 12, 31)
            year_data = {}
            for ind in chosen:
                series = df_full[ind].sort_index().dropna()
                year_series = series[(series.index >= year_start) & (series.index <= year_end)]
                if not year_series.empty:
                    # Resample to view frequency if needed
                    if freq != "MS":
                        year_series = year_series.resample(freq).sum()
                    year_data[ind] = year_series
            comparison_data[year] = year_data
        
        # Plot comparison chart
        for ind in chosen:
            color = colors.get(ind, "black")
            
            # Plot older year with dotted lines (no markers)
            if older_year in comparison_data and ind in comparison_data[older_year] and not comparison_data[older_year][ind].empty:
                year_data = comparison_data[older_year][ind]
                # Create x-axis labels for comparison (months/quarters)
                if freq == "MS":  # Monthly
                    x_labels = [d.strftime('%b') for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                elif freq == "QS":  # Quarterly
                    x_labels = [f'Q{(d.month-1)//3+1}' for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                else:  # Yearly
                    x_labels = [str(d.year) for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                
                ax2.plot(x_positions, year_data.values, 
                        linewidth=2.5, color=color, linestyle=":", alpha=0.9,
                        label=f"{ind} ({older_year})")
            
            # Plot newer year with solid lines (no markers)
            if newer_year in comparison_data and ind in comparison_data[newer_year] and not comparison_data[newer_year][ind].empty:
                year_data = comparison_data[newer_year][ind]
                # Create x-axis labels for comparison
                if freq == "MS":  # Monthly
                    x_labels = [d.strftime('%b') for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                elif freq == "QS":  # Quarterly
                    x_labels = [f'Q{(d.month-1)//3+1}' for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                else:  # Yearly
                    x_labels = [str(d.year) for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                
                ax2.plot(x_positions, year_data.values, 
                        linewidth=2.5, color=color, linestyle="-", alpha=0.9,
                        label=f"{ind} ({newer_year})")
        
        # Set comparison chart properties
        ax2.set_title(f"Year Comparison: {older_year} vs {newer_year} (Dotted: {older_year}, Solid: {newer_year})", fontsize=13)
        ax2.set_xlabel(f"Time Period ({view_mode})")
        ax2.set_ylabel("Value")
        ax2.grid(True, alpha=0.3)
        
        # Set x-axis ticks and labels for comparison chart
        if freq in ["MS", "QS"] and comparison_data:
            # Use the first available data to set x-ticks
            for year_data in comparison_data.values():
                if year_data:
                    first_data = next(iter(year_data.values()))
                    if not first_data.empty:
                        if freq == "MS":
                            x_labels = [d.strftime('%b') for d in first_data.index]
                        else:  # Quarterly
                            x_labels = [f'Q{(d.month-1)//3+1}' for d in first_data.index]
                        x_positions = np.arange(len(first_data))
                        ax2.set_xticks(x_positions)
                        ax2.set_xticklabels(x_labels)
                        break
        
        # Remove duplicate legend entries for comparison chart and place outside - FIXED LEGEND
        handles2, labels2 = ax2.get_legend_handles_labels()
        by_label2 = dict(zip(labels2, handles2))
        if by_label2:
            # FIXED: Movable legend
            legend2 = ax2.legend(by_label2.values(), by_label2.keys(), 
                               loc='upper left', bbox_to_anchor=(1.02, 1),
                               fontsize=9, frameon=True, fancybox=True, shadow=True,
                               borderpad=1, labelspacing=1)
            # ADDED: Make legend draggable
            legend2.set_draggable(True)

    # FIXED: Better layout adjustment to prevent legend cutoff
    fig.tight_layout()
    # Add more space on the right for the legend to prevent cutting
    plt.subplots_adjust(right=0.82)  # Reduced from 0.85 to 0.82 for better fit
    fig.autofmt_xdate()
    return fig, forecasts_out

def open_data_entry_window():
    """Open a window for data entry with professional design"""
    entry_window = tk.Toplevel(root)
    entry_window.title("Add Data to Database")
    entry_window.geometry("450x500")
    entry_window.configure(bg=ProfessionalTheme.COLORS['background'])
    
    # Apply modern style
    style = ttk.Style()
    style.configure("DataEntry.TFrame", background=ProfessionalTheme.COLORS['background'])
    
    main_frame = ttk.Frame(entry_window, style="DataEntry.TFrame", padding=20)
    main_frame.pack(fill="both", expand=True)
    
    # Title
    title_label = ttk.Label(main_frame, text="Add New Data Record", 
                           font=ProfessionalTheme.FONTS['title'],
                           foreground=ProfessionalTheme.COLORS['primary'],
                           background=ProfessionalTheme.COLORS['background'])
    title_label.pack(pady=(0, 20))
    
    # Create card for form
    form_card = CardFrame(main_frame, title="Data Entry Form")
    form_card.pack(fill="both", expand=True, padx=10, pady=10)
    
    def create_form_field(parent, label_text, var, row, **kwargs):
        ttk.Label(parent, text=label_text, font=ProfessionalTheme.FONTS['body']).grid(
            row=row, column=0, sticky="w", padx=(10, 5), pady=8)
        entry = ttk.Entry(parent, textvariable=var, width=25, font=ProfessionalTheme.FONTS['body'], **kwargs)
        entry.grid(row=row, column=1, sticky="ew", padx=(5, 10), pady=8)
        return entry

    def only_numbers(P):
        return P.isdigit() or P == ""

    # Register the validation with Tkinter
    vcmd = form_card.content_frame.register(only_numbers)

    # Form fields
    year_var = tk.StringVar()
    month_var = tk.StringVar()
    job_vacancies_var = tk.StringVar()
    registered_var = tk.StringVar()
    referred_var = tk.StringVar()
    placed_var = tk.StringVar()
    
    create_form_field(form_card.content_frame, "Year:", year_var, 0, validate="key", validatecommand=(vcmd, "%P"))
    #create_form_field(form_card.content_frame, "Month (1-12):", month_var, 1)
    create_form_field(form_card.content_frame, "Job Vacancies:", job_vacancies_var, 2, validate="key", validatecommand=(vcmd, "%P"))
    create_form_field(form_card.content_frame, "Registered Applicants:", registered_var, 3, validate="key", validatecommand=(vcmd, "%P"))
    create_form_field(form_card.content_frame, "Referred Applicants:", referred_var, 4, validate="key", validatecommand=(vcmd, "%P"))
    create_form_field(form_card.content_frame, "Placed Applicants:", placed_var, 5, validate="key", validatecommand=(vcmd, "%P"))

    month_options = [
    ("January", 1), ("February", 2), ("March", 3), ("April", 4),
    ("May", 5), ("June", 6), ("July", 7), ("August", 8),
    ("September", 9), ("October", 10), ("November", 11), ("December", 12)
    ]

    month_names = [name for name, num in month_options]

    # Label for month (same style as others)
    tk.Label(form_card.content_frame, text="Month:").grid(row=1, column=0, sticky="w")

    # Dropdown
    month_combobox = ttk.Combobox(
        form_card.content_frame, 
        values=month_names, 
        state="readonly"
    )
    month_combobox.grid(row=1, column=1, sticky="ew")

    def month_selected(event):
        selected = month_combobox.get()
        for n, num in month_options:
            if selected == n:
                month_var.set(num)
                break

    month_combobox.bind("<<ComboboxSelected>>", month_selected)
    
    # Configure grid weights
    form_card.content_frame.columnconfigure(1, weight=1)
    
    # Button frame
    button_frame = ttk.Frame(main_frame)
    button_frame.pack(fill="x", pady=20)
    
    def submit_data():
        try:
            year = int(year_var.get())
            month = int(month_var.get())
            job_vacancies = int(job_vacancies_var.get())
            registered = int(registered_var.get())
            referred = int(referred_var.get())
            placed = int(placed_var.get())
            
            if month < 1 or month > 12:
                messagebox.showerror("Error", "Month must be between 1 and 12")
                return
            
            success = add_data_to_db(year, month, job_vacancies, registered, referred, placed)
            if success:
                messagebox.showinfo("Success", "Data added/updated successfully!")
                entry_window.destroy()
                update_chart()  
            else:
                messagebox.showerror("Error", "Failed to add data to database")
                
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numbers for all fields")
    def fetch_data():
        try:
            year = int(year_var.get())
            month = int(month_var.get())  # already numeric because of dropdown

            conn = mysql.connector.connect(
                host="localhost",
                user="root",
                password="",
                database="indicators"
            )
            cursor = conn.cursor()

            query = """SELECT job_vacancies, registered_applicants, 
                            referred_applicants, placed_applicants
                    FROM indicators
                    WHERE year = %s AND month = %s"""
            cursor.execute(query, (year, month))
            data = cursor.fetchone()

            conn.close()

            if data:
                job_vacancies, registered, referred, placed = data
                job_vacancies_var.set(int(job_vacancies))
                registered_var.set(int(registered))
                referred_var.set(int(referred))
                placed_var.set(int(placed))

            else:
                job_vacancies_var.set("")
                registered_var.set("")
                referred_var.set("")
                placed_var.set("")
                messagebox.showwarning("Not Found", "No record for this Year + Month.")

        except ValueError:
            messagebox.showerror("Error", "Please enter valid numbers for all fields")
    
    def del_data():
    # Clear all entry fields
        year_var.set("")
        month_var.set("")
        job_vacancies_var.set("")
        registered_var.set("")
        referred_var.set("")
        placed_var.set("")

        # Clear the dropdown too if you're using one
        try:
            month_combobox.set("")
        except:
            pass  # ignore if no dropdown

    # Modern buttons using configured styles
    submit_btn = ttk.Button(button_frame, text="Submit Data", 
                           style="Primary.TButton", command=submit_data, width=15)
    submit_btn.pack(side="right", padx=(10, 0))

    del_btn = ttk.Button(button_frame, text="Clear", 
                           style="Primary.TButton", command=del_data, width=15)
    del_btn.pack(side="right", padx=(10, 0))

    fetch_btn = ttk.Button(button_frame, text="Fetch", 
                           style="Primary.TButton", command=fetch_data, width=15)
    fetch_btn.pack(side="right", padx=(10, 0))





    

# ---------------------------
# Professional GUI Setup
# ---------------------------
def setup_styles():
    """Configure modern ttk styles"""
    style = ttk.Style()
    
    # Configure theme
    style.theme_use('clam')
    
    # Configure colors for the entire application
    style.configure('.', 
                   background=ProfessionalTheme.COLORS['background'],
                   foreground=ProfessionalTheme.COLORS['text_dark'],
                   font=ProfessionalTheme.FONTS['body'])
    
    # Card style
    style.configure("Card.TFrame", 
                   background=ProfessionalTheme.COLORS['card_bg'],
                   relief="raised",
                   borderwidth=1)
    
    # Button styles - FIXED implementation
    style.configure("Primary.TButton",
                   background=ProfessionalTheme.COLORS['primary'],
                   foreground=ProfessionalTheme.COLORS['text_light'],
                   borderwidth=1,
                   focuscolor=ProfessionalTheme.COLORS['accent'])
    
    style.map("Primary.TButton",
             background=[('active', ProfessionalTheme.COLORS['accent']),
                        ('pressed', ProfessionalTheme.COLORS['secondary'])])
    
    style.configure("Accent.TButton",
                   background=ProfessionalTheme.COLORS['accent'],
                   foreground=ProfessionalTheme.COLORS['text_light'],
                   borderwidth=1)
    
    style.map("Accent.TButton",
             background=[('active', ProfessionalTheme.COLORS['primary']),
                        ('pressed', ProfessionalTheme.COLORS['secondary'])])
    
    # LabelFrame styles
    style.configure("TLabelframe",
                   background=ProfessionalTheme.COLORS['background'],
                   bordercolor=ProfessionalTheme.COLORS['light'])
    
    style.configure("TLabelframe.Label",
                   background=ProfessionalTheme.COLORS['card_bg'],
                   foreground=ProfessionalTheme.COLORS['primary'],
                   font=ProfessionalTheme.FONTS['subheading'])
    
    # Combobox style
    style.configure("TCombobox",
                   background=ProfessionalTheme.COLORS['card_bg'],
                   fieldbackground=ProfessionalTheme.COLORS['card_bg'])
    
    # Label styles
    style.configure("Title.TLabel",
                   font=ProfessionalTheme.FONTS['title'],
                   foreground=ProfessionalTheme.COLORS['primary'],
                   background=ProfessionalTheme.COLORS['background'])
    
    style.configure("Heading.TLabel",
                   font=ProfessionalTheme.FONTS['heading'],
                   foreground=ProfessionalTheme.COLORS['secondary'],
                   background=ProfessionalTheme.COLORS['background'])

# Create main application window
root = tk.Tk()
root.title("Professional Indicators Forecast Analyzer")
root.geometry("1400x900")

# Apply styles
setup_styles()

# Configure root background
root.configure(bg=ProfessionalTheme.COLORS['background'])

# Create main container with modern layout
main_container = ttk.Frame(root, padding="0")
main_container.pack(fill="both", expand=True)

# Header section
header_frame = ttk.Frame(main_container, style="Card.TFrame")
header_frame.pack(fill="x", padx=20, pady=10)

title_label = ttk.Label(header_frame, 
                       text="📊 Employment Indicators Forecast Analyzer", 
                       style="Title.TLabel")
title_label.pack(pady=15)


# Main content area
content_frame = ttk.Frame(main_container)
content_frame.pack(fill="both", expand=True, padx=20, pady=10)

# Left sidebar for controls
sidebar = CardFrame(content_frame, title="Analysis Controls", width=300)
sidebar.pack(side="left", fill="y", padx=(0, 10))

# Main chart area
chart_area = CardFrame(content_frame, title="Forecast Visualization")
chart_area.pack(side="right", fill="both", expand=True)

# ---------------------------
# Control Sections in Sidebar
# ---------------------------

# Data Selection Section
data_section = ttk.LabelFrame(sidebar.content_frame, text="Data Selection", 
                             padding=10)
data_section.pack(fill="x", padx=10, pady=5)

# Indicator selector
ttk.Label(data_section, text="Indicator:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=2)
indicator_var = tk.StringVar(value="All")
indicator_dropdown = ttk.Combobox(data_section, textvariable=indicator_var,
                                 values=["job_vacancies", "registered_applicants", 
                                        "referred_applicants", "placed_applicants", "All"],
                                 state="readonly", width=20)
indicator_dropdown.pack(fill="x", pady=(2, 10))

# View selector
ttk.Label(data_section, text="View Mode:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=2)
view_var = tk.StringVar(value="Monthly")
view_dropdown = ttk.Combobox(data_section, textvariable=view_var, 
                            values=["Monthly", "Quarterly", "Yearly"], 
                            state="readonly", width=20)
view_dropdown.pack(fill="x", pady=(2, 10))

# Date Range Section
date_section = ttk.LabelFrame(sidebar.content_frame, text="Date Range", 
                             padding=10)
date_section.pack(fill="x", padx=10, pady=5)

# Get available data for date ranges - FIXED: Get actual data range
_df = get_data()
if not _df.empty:
    # Get the actual years and months that have data
    available_years = sorted(_df.index.year.unique())
    available_months = sorted(_df.index.month.unique())
    
    # Set default range to show all available data
    default_start_year = available_years[0]
    default_end_year = available_years[-1]
    default_start_month = available_months[0]
    default_end_month = available_months[-1]
else:
    # Fallback if no data
    current_year = pd.Timestamp.now().year
    available_years = [current_year - 1, current_year, current_year + 1]
    default_start_year = current_year - 1
    default_end_year = current_year
    default_start_month = 1
    default_end_month = 12

# Create year options based on available data + future years for forecasting
min_year = min(available_years) if available_years else (pd.Timestamp.now().year - 5)
max_year = max(available_years) + 3 if available_years else (pd.Timestamp.now().year + 3)
year_options = [str(y) for y in range(min_year, max_year + 1)]

month_names = ["January", "February", "March", "April", "May", "June", 
               "July", "August", "September", "October", "November", "December"]

# Start date - FIXED: Set defaults to actual data range
ttk.Label(date_section, text="From:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=2)
start_frame = ttk.Frame(date_section)
start_frame.pack(fill="x", pady=2)

start_year_var = tk.StringVar(value=str(default_start_year))
start_year_dd = ttk.Combobox(start_frame, textvariable=start_year_var, 
                            values=year_options, state="readonly", width=8)
start_year_dd.pack(side="left", padx=(0, 5))

start_month_var = tk.StringVar(value=f"{default_start_month:02d}")
start_month_dd = ttk.Combobox(start_frame, textvariable=start_month_var, 
                             values=[f"{m:02d} - {month_names[i]}" for i, m in enumerate(range(1, 13))], 
                             state="readonly", width=12)
start_month_dd.set(f"{default_start_month:02d} - {month_names[default_start_month-1]}")
start_month_dd.pack(side="left")

# End date - FIXED: Set defaults to actual data range
ttk.Label(date_section, text="To:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=(10, 2))
end_frame = ttk.Frame(date_section)
end_frame.pack(fill="x", pady=2)

end_year_var = tk.StringVar(value=str(default_end_year))
end_year_dd = ttk.Combobox(end_frame, textvariable=end_year_var, 
                          values=year_options, state="readonly", width=8)
end_year_dd.pack(side="left", padx=(0, 5))

end_month_var = tk.StringVar(value=f"{default_end_month:02d}")
end_month_dd = ttk.Combobox(end_frame, textvariable=end_month_var, 
                           values=[f"{m:02d} - {month_names[i]}" for i, m in enumerate(range(1, 13))], 
                           state="readonly", width=12)
end_month_dd.set(f"{default_end_month:02d} - {month_names[default_end_month-1]}")
end_month_dd.pack(side="left")

# Model Configuration Section
model_section = ttk.LabelFrame(sidebar.content_frame, text="Model Configuration", 
                              padding=10)
model_section.pack(fill="x", padx=10, pady=5)

# Forecast model
use_linear_regression_var = tk.BooleanVar(value=False)
model_check = ttk.Checkbutton(model_section, text="Use Linear Regression Model", 
                             variable=use_linear_regression_var)
model_check.pack(anchor="w", pady=2)

# Smoothed values
show_smoothed_var = tk.BooleanVar(value=True)
smoothed_check = ttk.Checkbutton(model_section, text="Show Smoothed Values", 
                                variable=show_smoothed_var)
smoothed_check.pack(anchor="w", pady=2)

# Advanced Features Section
advanced_section = ttk.LabelFrame(sidebar.content_frame, text="Advanced Features", 
                                 padding=10)
advanced_section.pack(fill="x", padx=10, pady=5)

# Backtesting
show_backtest_var = tk.BooleanVar(value=False)
backtest_check = ttk.Checkbutton(advanced_section, text="Enable Backtesting", 
                                variable=show_backtest_var)
backtest_check.pack(anchor="w", pady=2)

# Backtest date
backtest_frame = ttk.Frame(advanced_section)
backtest_frame.pack(fill="x", pady=2)

ttk.Label(backtest_frame, text="Test Date:", font=ProfessionalTheme.FONTS['small']).pack(side="left")
available_dates = sorted(_df.index) if not _df.empty else []
backtest_date_options = [d.strftime('%Y-%m') for d in available_dates[-24:-1]]

backtest_date_var = tk.StringVar(value=backtest_date_options[-1] if backtest_date_options else "")
backtest_date_dd = ttk.Combobox(backtest_frame, textvariable=backtest_date_var, 
                               values=backtest_date_options, state="readonly", width=10)
backtest_date_dd.pack(side="left", padx=5)

# Year Comparison
compare_frame = ttk.Frame(advanced_section)
compare_frame.pack(fill="x", pady=10)

ttk.Label(compare_frame, text="Compare Years:", font=ProfessionalTheme.FONTS['small']).pack(anchor="w")

compare_years_frame = ttk.Frame(compare_frame)
compare_years_frame.pack(fill="x", pady=2)

compare_year1_var = tk.StringVar(value="")
compare_year1_dd = ttk.Combobox(compare_years_frame, textvariable=compare_year1_var, 
                               values=year_options, state="readonly", width=6)
compare_year1_dd.pack(side="left", padx=(0, 5))

ttk.Label(compare_years_frame, text="vs", font=ProfessionalTheme.FONTS['small']).pack(side="left", padx=5)

compare_year2_var = tk.StringVar(value="")
compare_year2_dd = ttk.Combobox(compare_years_frame, textvariable=compare_year2_var, 
                               values=year_options, state="readonly", width=6)
compare_year2_dd.pack(side="left", padx=(5, 0))

def clear_comparison():
    compare_year1_var.set("")
    compare_year2_var.set("")
    update_chart()

ttk.Button(compare_years_frame, text="Clear", command=clear_comparison, width=6).pack(side="left", padx=10)

# Action Buttons Section
action_section = ttk.Frame(sidebar.content_frame)
action_section.pack(fill="x", padx=10, pady=20)

# Data entry button
data_btn = ttk.Button(action_section, text="➕ Add Data", 
                     style="Primary.TButton", command=open_data_entry_window, width=20)
data_btn.pack(pady=5)

# Refresh button
refresh_btn = ttk.Button(action_section, text="🔄 Refresh Chart", 
                        style="Accent.TButton", command=lambda: update_chart(), width=20)
refresh_btn.pack(pady=5)

# ---------------------------
# Chart Area
# ---------------------------
chart_frame = ttk.Frame(chart_area.content_frame)
chart_frame.pack(fill="both", expand=True, padx=10, pady=10)
canvas = None
toolbar = None

def update_chart(*args):
    global canvas, toolbar
    try:
        s_year = int(start_year_var.get())
        e_year = int(end_year_var.get())
        # Extract month number from the combobox value (first 2 characters)
        s_month = int(start_month_var.get()[:2])
        e_month = int(end_month_var.get()[:2])
    except Exception:
        # Use defaults if parsing fails
        s_year = default_start_year
        e_year = default_end_year
        s_month = default_start_month
        e_month = default_end_month
    
    # Validate date range
    start_date = pd.Timestamp(s_year, s_month, 1)
    end_date = pd.Timestamp(e_year, e_month, 1)
    
    if start_date > end_date:
        # Swap if start is after end
        start_year_var.set(str(e_year))
        end_year_var.set(str(s_year))
        start_month_var.set(end_month_var.get())
        end_month_var.set(start_month_var.get())
        return

    # Get comparison years if both are selected
    compare_years = None
    if compare_year1_var.get() and compare_year2_var.get():
        try:
            compare_years = [int(compare_year1_var.get()), int(compare_year2_var.get())]
        except ValueError:
            compare_years = None

    # Get backtest date if enabled
    backtest_date = None
    if show_backtest_var.get() and backtest_date_var.get():
        try:
            backtest_date = pd.to_datetime(backtest_date_var.get() + '-01')
        except:
            backtest_date = None

    fig, forecasts = forecast_plot(indicator_var.get(), view_var.get(), 
                                  s_year, s_month, e_year, e_month, compare_years,
                                  show_smoothed=show_smoothed_var.get(),
                                  show_backtest=show_backtest_var.get(),
                                  backtest_date=backtest_date,
                                  use_linear_regression=use_linear_regression_var.get())

    if canvas:
        canvas.get_tk_widget().destroy()
        toolbar.destroy()

    canvas = FigureCanvasTkAgg(fig, master=chart_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    toolbar = NavigationToolbar2Tk(canvas, chart_frame)
    toolbar.update()
    canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

# Trace changes for all control variables
indicator_var.trace_add("write", update_chart)
view_var.trace_add("write", update_chart)
start_year_var.trace_add("write", update_chart)
start_month_var.trace_add("write", update_chart)
end_year_var.trace_add("write", update_chart)
end_month_var.trace_add("write", update_chart)
compare_year1_var.trace_add("write", update_chart)
compare_year2_var.trace_add("write", update_chart)
show_smoothed_var.trace_add("write", update_chart)
show_backtest_var.trace_add("write", update_chart)
backtest_date_var.trace_add("write", update_chart)
use_linear_regression_var.trace_add("write", update_chart)

# Initial chart update
update_chart()
root.mainloop()